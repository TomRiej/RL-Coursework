import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import pandas as pd

class RivestPlotter:
    def __init__(self, path=""):
        if not path:
            print("No path provided, initialising empty plotter..."+
                "\nUse plotter.load(filepath) to load data.")

        self.path = path
        self.load(path)

    def load(self, path):
        try:
            self.path = path
            self.data = pd.read_csv(path)
            print(self.data.head())
        except FileNotFoundError:
            print(f"File not found: {path}")
            self.data = pd.DataFrame()


    def _plot_return(self, ax, to_plot):
        ax.plot(self.data[to_plot],
                self.data['ep_return'])
        ax.set_title(f'Return over {to_plot}s')
        ax.set_xlabel(f'{to_plot}')
        ax.set_ylabel('Return')

    def _plot_td_error(self, ax, to_plot):
        ax.plot(self.data[to_plot],
                self.data['td_err_mean'])
        ax.axhline(y=0, color='g', linestyle='--', label='Ideal')
        ax.set_title(f'TD Error over {to_plot}s')
        ax.set_xlabel(f'{to_plot}')
        ax.set_ylabel('TD Error')

    def _plot_mean_cos(self, ax, to_plot):
        ax.plot(self.data[to_plot],
                self.data['mean_cos'])
        ax.set_title(f'Mean Cosine similarity of U rows over {to_plot}s')
        ax.set_xlabel(f'{to_plot}')
        ax.set_ylabel('Mean Cosine similarity')
        ax.axhline(y=1, color='r', linestyle='--', label='Same direction')
        ax.set_ylim(0, 1.1)

    def _plot_h_mean(self, ax, to_plot):
        ax.plot(self.data[to_plot],
                self.data['h_mean'])
        ax.set_title(f'h_mean over {to_plot}s')
        ax.set_xlabel(f'{to_plot}')
        ax.set_ylabel('h_mean')

    def _plot_f_prime(self, ax, to_plot):
        ax.plot(self.data[to_plot],
                self.data['f_prime'])
        ax.set_title(f'f_prime over {to_plot}s')
        ax.set_xlabel(f'{to_plot}')
        ax.set_ylabel('f_prime')
        ax.axhline(y=0, color='r', linestyle='--', label='Cortex died')
        ax.legend()

    def training_curves(self, to_plot='timestep'):
        fig, axes = plt.subplots(3, 2, figsize=(10, 8))
        axes = axes.flatten()

        # Plot curves of interest
        self._plot_return(axes[0], to_plot)
        self._plot_td_error(axes[1], to_plot)
        self._plot_mean_cos(axes[2], to_plot)
        self._plot_h_mean(axes[3], to_plot)
        self._plot_f_prime(axes[4], to_plot)

        for ax in axes:
            ax.grid(True, linestyle='--')
            # Episodes are integers: only put ticks on whole numbers
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))

        fig.tight_layout()
        plt.show()


if __name__ == "__main__":
    plotter = RivestPlotter("Contribution/logs/tensorboard/rivest_env0_11110_seed0_20261211-132948.csv")
    plotter.training_curves(to_plot='timestep')
