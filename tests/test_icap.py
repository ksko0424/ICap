import unittest

import torch
from torch.testing import assert_close

from icap_torch import aggregate, backward, project


class ProjectionTests(unittest.TestCase):
    def test_readme(self):
        rows = torch.tensor([[1.0, 0.0], [-2.0, 1.0]])
        saved = rows.clone()
        assert_close(project(rows), torch.tensor([[1.0, 0.0], [0.0, 1.0]]))
        assert_close(aggregate(rows), torch.tensor([1.0, 1.0]))
        assert_close(rows, saved)

    def test_project_before_summing(self):
        # Opposing and aligned components would cancel if we summed them first.
        rows = torch.tensor([[1.0, 0.0], [-3.0, 1.0], [3.0, 1.0]])
        assert_close(aggregate(rows), torch.tensor([4.0, 2.0]))

    def test_aligned_and_orthogonal_rows_unchanged(self):
        rows = torch.tensor([[1.0, 2.0], [2.0, 4.0], [-2.0, 1.0]])
        assert_close(project(rows), rows)
        assert_close(aggregate(rows), rows.sum(dim=0))

    def test_zero_and_small_anchors(self):
        for value in (0.0, 1e-13, 1e-12):
            rows = torch.tensor([[value, 0.0], [-1.0, 1.0]], dtype=torch.float64)
            assert_close(project(rows), rows, atol=0, rtol=0)
        zero = torch.zeros(3, 2)
        assert_close(project(zero, eps=0), zero)

    def test_small_active_anchor_and_tiny_other_row(self):
        rows = torch.tensor(
            [[1e-8, 0.0], [-1.0, 2.0], [-1e-13, 0.0]], dtype=torch.float64
        )
        expected = rows.clone()
        expected[1, 0] = 0
        assert_close(project(rows), expected, atol=0, rtol=0)

    def test_one_task(self):
        rows = torch.tensor([[1.0, -3.0]])
        assert_close(aggregate(rows), rows[0])

    def test_extreme_finite_scales(self):
        for magnitude in (1e-30, 1e30):
            rows = torch.tensor([[magnitude, 0.0], [-2.0, 1.0]])
            assert_close(project(rows, eps=0)[1], torch.tensor([0.0, 1.0]))

    def test_nonfinite_gradients_fail_before_writing(self):
        p = torch.tensor(1.0, requires_grad=True)
        with self.assertRaisesRegex(ValueError, "finite"):
            backward([p, p * float("nan")], [p])
        self.assertIsNone(p.grad)

    def test_noncontiguous_and_nondefault_anchor(self):
        rows = torch.tensor([[-1.0, 1.0, 2.0], [3.0, 0.0, 0.0]]).T
        self.assertFalse(rows.is_contiguous())
        assert_close(aggregate(rows, anchor=1), torch.tensor([3.0, 3.0]))

    def test_geometry_against_independent_scalar_formula(self):
        rng = torch.Generator().manual_seed(12)
        for dtype in (torch.float32, torch.float64):
            rows = torch.randn(7, 23, generator=rng, dtype=dtype)
            for anchor, a in enumerate(rows):
                expected = torch.stack(
                    [g - min(g.dot(a).item(), 0.0) * a / a.dot(a) for g in rows]
                )
                actual = project(rows, anchor=anchor)
                assert_close(actual, expected)
                assert_close(actual[anchor], a, atol=0, rtol=0)
                self.assertTrue(torch.all(actual @ a >= -1e-5))
                assert_close(aggregate(rows, anchor=anchor), expected.sum(0))

    def test_invalid_inputs(self):
        for invalid in (torch.zeros(2), torch.zeros(0, 3), torch.zeros(2, 0)):
            with self.assertRaises(ValueError):
                project(invalid)
        for i in (-1, 2, True):
            with self.assertRaises(ValueError):
                project(torch.eye(2), anchor=i)
        for eps in (-0.1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                aggregate(torch.eye(2), eps=eps)
        with self.assertRaises(TypeError):
            aggregate(torch.tensor([[1, 2]]))


class BackwardTests(unittest.TestCase):
    def test_two_task_example(self):
        from examples.two_tasks import one_step

        for method, expected in (("sum", 0.605), ("icap", 0.405)):
            before, after = one_step(method)
            self.assertAlmostEqual(before, 0.5)
            self.assertAlmostEqual(after, expected)

    def test_scalar_loss_weights_are_preserved(self):
        w = torch.tensor([1.0, 2.0], requires_grad=True)
        backward([2 * w[0], -w[0] + 3 * w[1]], [w])
        assert_close(w.grad, torch.tensor([2.0, 3.0]))

    def test_global_projection_across_parameters(self):
        # The global dot product is -1. Projecting each scalar on its own gives a different result.
        x, y = (torch.tensor(0.0, requires_grad=True) for _ in range(2))
        backward([x + y, -3 * x + 2 * y], [x, y])
        assert_close(x.grad, torch.tensor(-1.5))
        assert_close(y.grad, torch.tensor(3.5))

    def test_shared_graph_and_parameter_generator(self):
        model = torch.nn.Linear(2, 1, bias=False)
        out = model(torch.tensor([[1.0, -2.0]])).sum()
        backward([-2 * out, out], model.parameters(), anchor=1)
        assert_close(model.weight.grad, torch.tensor([[1.0, -2.0]]))

    def test_partial_use_frozen_and_unused_parameters(self):
        shared, head, unused = (torch.tensor(1.0, requires_grad=True) for _ in range(3))
        frozen = torch.tensor(1.0)
        backward([shared, -shared + 2 * head], [shared, head, unused, frozen])
        assert_close(shared.grad, torch.tensor(1.0))
        assert_close(head.grad, torch.tensor(2.0))
        self.assertIsNone(unused.grad)
        self.assertIsNone(frozen.grad)

    def test_accumulation_and_retention(self):
        p = torch.tensor([2.0, -1.0], requires_grad=True)
        losses = [p.square().sum(), -p.square().sum()]
        backward(losses, [p], retain_graph=True)
        backward(losses, [p])
        assert_close(p.grad, 4 * p.detach())

    def test_bad_arguments_fail_before_writing(self):
        p = torch.ones(2, requires_grad=True)
        for args in (
            ([], [p]),
            ([p], [p]),
            ([p.sum()], []),
            ([p.sum()], [p, p]),
            ([p.sum().detach()], [p]),
        ):
            with self.assertRaises(ValueError):
                backward(*args)
        self.assertIsNone(p.grad)

    def test_sparse_gradients_are_rejected(self):
        table = torch.nn.Embedding(3, 2, sparse=True)
        with self.assertRaisesRegex(TypeError, "sparse"):
            backward([table(torch.tensor([1])).sum()], table.parameters())
        self.assertIsNone(table.weight.grad)


if __name__ == "__main__":
    unittest.main()
