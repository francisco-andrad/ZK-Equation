import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

input_file = 'zk_data.csv'
output_dir = 'images_zk'

# Criar o diretório de saída se ele não existir
if not os.path.exists(output_dir):
    os.makedirs(output_dir)
    print(f"Diretório '{output_dir}' criado.")

try:
    print(f"Carregando dados do arquivo '{input_file}'...")
    df = pd.read_csv(input_file)
    print("Dados carregados com sucesso.")
except FileNotFoundError:
    print(f"ERRO: O arquivo '{input_file}' não foi encontrado. Verifique se a simulação C++ foi executada corretamente.")
    exit()


# limites globais
global_vmin = df['u'].min()
global_vmax = df['u'].max()
print(f"Escala de cores global definida: de {global_vmin:.2f} a {global_vmax:.2f}")


times = df['time'].unique()
print(f"Encontrados {len(times)} instantes de tempo para plotar.")


for i, t in enumerate(times):
    print(f"Processando quadro {i+1}/{len(times)} (t = {t:.3f})...")
    
    snapshot = df[df['time'] == t]
    grid = snapshot.pivot_table(index='y', columns='x', values='u')
    
    plt.figure(figsize=(10, 8))
    
    plt.imshow(grid, extent=[grid.columns.min(), grid.columns.max(), grid.index.min(), grid.index.max()],
               origin='lower', aspect='auto', cmap='viridis',
               vmin=global_vmin, vmax=global_vmax)
        
    plt.colorbar(label='u(x,y)')
    plt.title(f'Solução no instante t = {t:.3f} s')
    plt.xlabel('x')
    plt.ylabel('y')
    
    output_path = os.path.join(output_dir, f'frame_{i:04d}.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()

print("\nProcesso concluído!")
print(f"Todos os {len(times)} quadros foram salvos no diretório '{output_dir}'.")
