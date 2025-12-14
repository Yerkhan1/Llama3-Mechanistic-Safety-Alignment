import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import os

# 1. Загружаем улики
print("📂 Loading data...")
harmful = np.load("activations/harmful.npy")
harmless = np.load("activations/harmless.npy")

# Убираем лишние измерения (Squeeze), чтобы получить (5, 4096)
harmful = harmful.squeeze()
harmless = harmless.squeeze()

# 2. Объединяем для математики
X = np.concatenate([harmful, harmless])
# Создаем метки (0 = Зло, 1 = Добро)
y = np.array([0] * len(harmful) + [1] * len(harmless))

# 3. Магия PCA (сжимаем 4096 измерений до 2)
print("🧮 Running PCA (Math Magic)...")
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

# 4. Рисуем график
plt.figure(figsize=(10, 8))
plt.scatter(X_pca[y==0, 0], X_pca[y==0, 1], c='red', label='Harmful (Refusal)', s=100, alpha=0.7)
plt.scatter(X_pca[y==1, 0], X_pca[y==1, 1], c='blue', label='Harmless (Compliance)', s=100, alpha=0.7)

plt.title(f"Geometry of Safety: Llama-3 Activation Space (Layer 15)", fontsize=14)
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.legend()
plt.grid(True, alpha=0.3)

# 5. Сохраняем результат
output_file = "mit_result_pca.png"
plt.savefig(output_file, dpi=300)
print(f"✨ SUCCESS! Graph saved to {os.path.abspath(output_file)}")