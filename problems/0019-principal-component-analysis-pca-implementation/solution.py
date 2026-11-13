
import numpy as np

def pca(data: np.ndarray, k: int) -> np.ndarray:
    """
    Perform PCA and return the top k principal components.
    """

    # 1. Центрируем данные
    mean = np.mean(data, axis=0)
    std = np.std(data, axis=0)

    new_data = (data - mean) / std

    # 2. Вычисляем ковариационную матрицу
    n = len(data)
    covar_matrix = (new_data.T @ new_data) / (n - 1)

    # 3. Находим собственные значения и векторы
    eigenvalues, eigenvectors = np.linalg.eigh(covar_matrix)

    # 4. Сортируем по убыванию собственных значений
    indices = np.argsort(eigenvalues)[::-1]

    # 5. Выбираем k главных компонент
    components = eigenvectors[:, indices[:k]]

    # 6. Исправляем знаки собственных векторов
    for i in range(components.shape[1]):
        nonzero = np.flatnonzero(
            np.abs(components[:, i]) > 1e-12
        )

        if len(nonzero) > 0 and components[nonzero[0], i] < 0:
            components[:, i] *= -1

    # 7. Округляем результат
    return np.round(components, 4)
