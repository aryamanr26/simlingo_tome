import json
import os

input_file = 'tome/examples/2_visualization_timm.ipynb'
output_file = 'tome/examples/visualization_timm.py'

if not os.path.exists(input_file):
    print(f"Error: {input_file} not found.")
    exit(1)

try:
    with open(input_file, 'r') as f:
        nb = json.load(f)

    code_cells = []
    for cell in nb['cells']:
        if cell['cell_type'] == 'code':
            source = ''.join(cell['source'])
            code_cells.append(source)
    
    content = '\n\n'.join(code_cells)
    
    with open(output_file, 'w') as f:
        f.write(content)
    
    print(f"Successfully converted {input_file} to {output_file}")

except Exception as e:
    print(f"An error occurred: {e}")
