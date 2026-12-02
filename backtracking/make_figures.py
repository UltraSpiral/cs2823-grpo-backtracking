"""One command for everything the paper and poster read from saved results.

python -m backtracking.make_figures

Runs, in order: backtracking.figures (figures and run tables), backtracking.figure_first_attempt
(Figure 2), backtracking.summary_table (per-arm numbers quoted in the text). All output goes to
paper/figures/. Nothing here needs a GPU or the model.
"""
import subprocess
import sys

COMMANDS = [
    ['backtracking.figures', '--runs', 'runs/runpod', '--tabular', 'runs/tabular', '--out', 'paper/figures'],
    ['backtracking.figure_first_attempt'],
    ['backtracking.summary_table', '--runs', 'runs/runpod', '--out', 'paper/figures/summary_numbers.md'],
]

if __name__ == '__main__':
    for command in COMMANDS:
        print('==', ' '.join(command), flush=True)
        quiet = command[0].endswith('summary_table')
        subprocess.run([sys.executable, '-m', *command], check=True,
                       stdout=subprocess.DEVNULL if quiet else None)
    print('done: paper/figures/')
