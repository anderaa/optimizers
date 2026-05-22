# optimizers

A tutorial notebook that walks through gradient based optimization, starting from the simplest possible recipe and adding one idea at a time. Each method addresses a specific failure of the one before it.

## The setup

We optimize a 2D nonconvex function with multiple local minima,

$$y = 3 \sin(x_1) + 0.1\, x_1^2 + 0.1\, x_2^2 - 2$$

The sine term creates bumps along the `x1` axis. The quadratic terms pull everything back toward the origin, so the function has a single global minimum at roughly `x1 = -1.47`, with several shallower local minima around it. Along `x2` the function is just a parabolic bowl, which keeps that axis boring so we can focus on `x1`.

Every method runs from `[7.5, 7.5]`, a starting point chosen so vanilla gradient descent gets stuck in a local minimum at `x1 ≈ 4.4`. The interesting question is which methods can escape that basin and find the global minimum.

## What's in the notebook

The numbered sections introduce new methods. Subsections explore a property of the current method without changing it.

1. **Gradient descent.** The baseline. Works from an easy start, gets stuck from the hard start.
2. **Stochastic gradient descent.** Add Gaussian noise to the gradient. The path becomes a biased random walk that can occasionally jump ridges. A small amount of noise is not enough to escape on its own.
3. **Learning rate decay.** Start with a large learning rate and shrink it linearly. Big early steps explore. Small late steps settle.
4. **Momentum.** Step in the direction of an exponentially weighted average of recent gradients. Smooths out noise and builds inertia along consistent directions.
5. **Adagrad.** Per coordinate adaptive learning rates based on the running sum of squared gradients. Useful when different coordinates need different step sizes. The effective learning rate falls fast.
6. **RMSProp.** Like Adagrad but with an exponential moving average of squared gradients instead of a running sum. The effective learning rate no longer decays to zero.
7. **Adam.** Combines momentum (first moment EMA of the gradient) with RMSProp style scaling (second moment EMA of the squared gradient). The default optimizer in most modern deep learning code.

## How convergence works

With noisy gradients the gradient norm has a floor of roughly `noise_scale` and never gets near zero, so a textbook "is the gradient tiny?" test cannot fire. Every optimizer in this notebook uses a position drift test instead. Convergence means the optimizer has moved less than `tol` over the last `K` iterations. At a minimum the path bounces around in a small region, so drift is small and the test fires.

Defaults are `tol=0.15` and `K=200` across all methods, so iteration counts are directly comparable.

## Reproducibility

`np.random.seed(0)` runs at the top of the notebook, and again at the top of each section that uses noisy gradients. This means every section sees the same fresh noise stream regardless of execution order. Rerunning a single cell gives the same result as a full Restart-and-Run-All.

## Running it

```
pip install numpy matplotlib scipy jupyter
jupyter notebook gradient_descent.ipynb
```

Or open the notebook directly in VS Code or any environment that knows how to run `.ipynb` files. There are no other source files in the repo.
