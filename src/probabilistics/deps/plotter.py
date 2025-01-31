"""Plotter class"""

import numpy as np
import matplotlib
from matplotlib.colors import rgb2hex
from bokeh.models import ColumnDataSource, LabelSet
from bokeh.io import show
from bokeh.plotting import figure
from bokeh.layouts import row


class Plotter:
    """Plotter class for plotting stochastic functions"""

    @staticmethod
    def get_sample_figure(samples, h, w):
        """
        Generates a heatmap-like figure for visualizing sequences
        """
        plot_samples = figure(
            title="# of Vehicles vs Time",
            x_axis_label="Sample Index",
            width=w,
            height=h)

        palette = ['#1f59b9', '#f9b749', '#9528c7']
        colors = [palette[i] for i in samples]
        index = list(range(len(samples)))
        plot_samples.rect(index, y=0.3, width=1,
                          height=1, color=colors)
        plot_samples.yaxis.visible = False

        return plot_samples

    @staticmethod
    def get_matrix_figure(p, h, title='Stochastic Matrix'):
        """
        Plots a matrix as a heatmap
        """
        map_range = ['s0', 's1', 's2']

        plot_matrix = figure(
            title=title, width=h,
            height=h, toolbar_location=None,
            x_range=map_range, y_range=map_range
        )
        x = [0.5, 1.5, 2.5, 0.5, 1.5, 2.5, 0.5, 1.5, 2.5]
        y = [0.5, 0.5, 0.5, 1.5, 1.5, 1.5, 2.5, 2.5, 2.5]

        # pylint: disable=E1101
        cmap = matplotlib.cm.jet
        matrix_colors = [rgb2hex(cmap(c)) for c in p.flatten()]
        plot_matrix.rect(x, y, color=matrix_colors, width=1, height=1)

        label_source = ColumnDataSource(data={
            "x": x,
            "y": y,
            "vals": np.round(p.flatten(), 3)
        })
        labels = LabelSet(x='x', y='y', text='vals',
                          x_offset=-12, y_offset=-5, source=label_source,
                          text_font_size='1em', text_color='white')

        plot_matrix.add_layout(labels)
        # plot_matrix.add_tools(HoverTool(tooltips=None))
        return plot_matrix

    @staticmethod
    def plot_sequence(p, samples, h=175, w=1000):
        """
        plot sequence of data
        """
        plot_samples = Plotter.get_sample_figure(samples, h, w)
        plot_matrix = Plotter.get_matrix_figure(p, h)

        show(row(plot_matrix, plot_samples))

    @staticmethod
    def plot_row(plot1, plot2):
        """
        plot 2 plots in row
        """

        show(row(plot1, plot2))

    @staticmethod
    def plot_estimation_error(lengths, errors):
        """Plot estimator errors function"""
        fig = figure(title="Estimation Error", x_axis_label='# of Observations Used (L)',
                     y_axis_label='Sum of Squared Error')
        fig.line(x=lengths, y=errors)
        show(fig)

    @staticmethod
    def plot_pca_results(traffic_states, p_components):
        """Plotting pca results"""
        cmap = {0: 'navy', 1: 'green', 2: 'red'}  # color coding the original traffic states
        colors = [cmap[c] for c in traffic_states]

        p = figure()
        p.circle(p_components[:, 0], p_components[:, 1], size=5, color=colors, alpha=0.5)

        show(p)
