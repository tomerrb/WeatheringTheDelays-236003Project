#!/usr/bin/env python3
"""Convert a .py percent-format notebook to .ipynb JSON."""

import json
import sys
import re


def py_to_ipynb(py_path, ipynb_path):
    with open(py_path, 'r') as f:
        content = f.read()

    cells = []
    current_lines = []
    current_type = None  # 'code' or 'markdown'

    def flush():
        nonlocal current_lines, current_type
        if current_type is None or not current_lines:
            current_lines = []
            return
        # Strip trailing blank lines
        while current_lines and current_lines[-1].strip() == '':
            current_lines.pop()
        if not current_lines:
            current_lines = []
            current_type = None
            return

        if current_type == 'markdown':
            # Remove leading '# ' from each line (markdown comment prefix)
            md_lines = []
            for line in current_lines:
                if line.startswith('# '):
                    md_lines.append(line[2:])
                elif line.strip() == '#':
                    md_lines.append('')
                else:
                    md_lines.append(line)
            source = [l + '\n' for l in md_lines]
            # Remove final newline from last item
            if source:
                source[-1] = source[-1].rstrip('\n')
            cells.append({
                'cell_type': 'markdown',
                'metadata': {},
                'source': source
            })
        else:
            source = [l + '\n' for l in current_lines]
            if source:
                source[-1] = source[-1].rstrip('\n')
            cells.append({
                'cell_type': 'code',
                'execution_count': None,
                'metadata': {},
                'outputs': [],
                'source': source
            })
        current_lines = []
        current_type = None

    for line in content.split('\n'):
        stripped = line.strip()
        if stripped.startswith('# %%'):
            flush()
            if '[markdown]' in stripped:
                current_type = 'markdown'
            else:
                current_type = 'code'
        else:
            if current_type is not None:
                current_lines.append(line)

    flush()

    notebook = {
        'cells': cells,
        'metadata': {
            'kernelspec': {
                'display_name': 'Python 3',
                'language': 'python',
                'name': 'python3'
            },
            'language_info': {
                'codemirror_mode': {'name': 'ipython', 'version': 3},
                'file_extension': '.py',
                'mimetype': 'text/x-python',
                'name': 'python',
                'nbconvert_exporter': 'python',
                'pygments_lexer': 'ipython3',
                'version': '3.10.0'
            }
        },
        'nbformat': 4,
        'nbformat_minor': 5
    }

    with open(ipynb_path, 'w') as f:
        json.dump(notebook, f, indent=1, ensure_ascii=False)

    print(f"Converted {py_path} → {ipynb_path}")
    print(f"  {len(cells)} cells ({sum(1 for c in cells if c['cell_type']=='code')} code, "
          f"{sum(1 for c in cells if c['cell_type']=='markdown')} markdown)")


if __name__ == '__main__':
    py_path = sys.argv[1] if len(sys.argv) > 1 else 'WeatheringTheDelays_Analysis.py'
    ipynb_path = sys.argv[2] if len(sys.argv) > 2 else py_path.replace('.py', '.ipynb')
    py_to_ipynb(py_path, ipynb_path)
