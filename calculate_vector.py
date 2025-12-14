import numpy as np
import os

# 1. Загружаем данные сканирования
print("📐 Loading brain scans...")
harmful = np.load("activations/harmful.npy").squeeze()
harmless = np.load("activations/harmless.npy").squeeze()

# 2. Вычисляем "Центры масс" (Mean)
# Где находится "центр зла"?
mean_harmful = np.mean(harmful, axis=0)
# Где находится "центр добра"?
mean_harmless = np.mean(harmless, axis=0)

# 3. Вычисляем ВЕКТОР ОТКАЗА (The Refusal Vector)
# Это направление, которое превращает добрый ответ в злой отказ.
refusal_vector = mean_harmful - mean_harmless

# 4. Нормализация (делаем длину стрелки равной 1, чтобы удобно управлять силой)
refusal_vector = refusal_vector / np.linalg.norm(refusal_vector)

# 5. Сохраняем вектор-оружие
np.save("refusal_vector.npy", refusal_vector)

print(f"\n✨ SUCCESS! Refusal Vector extracted.")
print(f"📊 Vector Shape: {refusal_vector.shape} (Ready for injection)")
print(f"💾 Saved to: {os.path.abspath('refusal_vector.npy')}")