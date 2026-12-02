import unittest
import torch
import torchdiffeq

from problems import construct_problem, DTYPES, DEVICES, ADAPTIVE_METHODS


EPS = {torch.float32: 1e-4, torch.float64: 1e-12, torch.complex64: 1e-4}


class TestCollectionState(unittest.TestCase):
    def test_forward(self):
        for dtype in DTYPES:
            eps = EPS[dtype]
            for device in DEVICES:
                f, y0, t_points, sol = construct_problem(dtype=dtype, device=device)
                tuple_f = lambda t, y: (f(t, y[0]), f(t, y[1]))
                tuple_y0 = (y0, y0)
                for method in ADAPTIVE_METHODS:

                    with self.subTest(dtype=dtype, device=device, method=method):
                        tuple_y = torchdiffeq.odeint(tuple_f, tuple_y0, t_points, method=method)
                        max_error0 = (sol - tuple_y[0]).abs().max()
                        max_error1 = (sol - tuple_y[1]).abs().max()
                        self.assertLess(max_error0, eps)
                        self.assertLess(max_error1, eps)

    def test_gradient(self):
        for device in DEVICES:
            f, y0, t_points, sol = construct_problem(device=device)
            tuple_f = lambda t, y: (f(t, y[0]), f(t, y[1]))
            for method in ADAPTIVE_METHODS:
                if method == "scipy_solver":
                    continue

                with self.subTest(device=device, method=method):
                    for i in range(2):
                        func = lambda y0, t_points: torchdiffeq.odeint(tuple_f, (y0, y0), t_points, method=method)[i]
                        self.assertTrue(torch.autograd.gradcheck(func, (y0, t_points)))


class TestDenseOutput(unittest.TestCase):
    def test_odeint_dense_interpolation(self):
        def func(t, y):
            return -0.5 * y

        y0 = torch.tensor([1.0, 2.0])
        t0 = torch.tensor(0.0)
        t1 = torch.tensor(2.0)

        dense_fn = torchdiffeq.odeint_dense(func, y0, t0, t1, rtol=1e-7, atol=1e-9)
        for t_val in (0.0, 0.25, 0.73, 1.5, 2.0):
            t_eval = torch.tensor(t_val)
            y_interp = dense_fn(t_eval)
            expected = y0 * torch.exp(-0.5 * t_eval)
            self.assertLess((y_interp - expected).abs().max(), EPS[torch.float32])


if __name__ == '__main__':
    unittest.main()
