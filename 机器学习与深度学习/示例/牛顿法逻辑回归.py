"""Four full Newton steps for unregularized binary logistic regression.

Run with Python, NumPy and Matplotlib. The figure is saved beside this file.
The deliberately overlapping labels give a finite optimum for this example.
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    x = np.array([0., 1., 2., 3.])
    y = np.array([0., 1., 0., 1.])
    design = np.column_stack([x, np.ones(len(x))])
    theta = np.zeros(2)  # [weight, intercept]
    records = []
    print('step    weight     intercept    mean_loss     probabilities')
    for step in range(5):
        scores = design @ theta
        probabilities = 1 / (1 + np.exp(-scores))
        loss = np.mean(np.logaddexp(0, scores) - y * scores)
        gradient = design.T @ (probabilities - y) / len(y)
        curvature = probabilities * (1 - probabilities)
        hessian = design.T @ (curvature[:, None] * design) / len(y)
        records.append((theta.copy(), float(loss)))
        print(f'{step:4d} {theta[0]:11.6f} {theta[1]:13.6f} {loss:12.9f}  '
              + ' '.join(f'{p:.6f}' for p in probabilities))
        if step == 4:
            break
        delta = np.linalg.solve(hessian, gradient)
        if step == 0:
            assert np.allclose(gradient, [-0.25, 0])
            assert np.allclose(hessian, [[0.875, 0.375], [0.375, 0.25]])
            assert np.allclose(delta, [-0.8, 1.2])
        # Full step is appropriate for this example. General use may need damping.
        theta = theta - delta
    assert np.all(np.diff([r[1] for r in records]) <= 1e-12)
    assert np.linalg.norm(gradient) < 1e-9

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.1), layout='constrained')
    axes[0].plot(range(5), [r[1] for r in records], 'o-', color='#245ca6')
    axes[0].set(xlabel='Completed Newton updates', ylabel='Mean cross-entropy',
                title='Loss after each update', xticks=range(5))
    axes[0].grid(alpha=0.2)
    grid = np.linspace(-0.35, 3.35, 250)
    for step, style, color in [(0, '--', '#777777'), (1, '-', '#d58a15'),
                               (4, '-', '#245ca6')]:
        params = records[step][0]
        curve = 1 / (1 + np.exp(-(grid * params[0] + params[1])))
        axes[1].plot(grid, curve, style, color=color, label=f'After {step} updates')
    axes[1].scatter(x, y, color='black', marker='x', s=65, label='Observed labels', zorder=4)
    axes[1].axhline(0.5, color='#aaaaaa', linewidth=0.8)
    axes[1].set(xlabel='Input feature x', ylabel='P(y=1 | x)',
                ylim=(-0.08, 1.08), title='Predicted probabilities')
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.2)
    fig.savefig(Path(__file__).with_suffix('.png'), dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    main()
