import matplotlib.pyplot as plt
import numpy as np
import math
from scipy.stats import norm, chi2
from scipy.interpolate import interp1d


# 1. Чтение данных из файла
def read_data(filename):
    with open(filename, 'r') as file:
        data = [float(line.strip()) for line in file if line.strip()]
    return data


def calculate_k(n):
    return int(1 + 3.322 * math.log10(n)) if n > 0 else 1


# 2. Группировка данных
def group_data(data, k):
    min_val, max_val = min(data), max(data)
    interval_width = (max_val - min_val) / k
    intervals = []
    centers = []
    counts = []
    relative_freqs = []
    density = []

    for i in range(k):
        lower = min_val + i * interval_width
        upper = lower + interval_width
        center = (lower + upper) / 2
        count = sum(1 for x in data if lower <= x < upper) if i < k - 1 else sum(1 for x in data if lower <= x <= upper)
        rel_freq = count / len(data)
        dens = rel_freq / interval_width

        intervals.append((lower, upper))
        centers.append(center)
        counts.append(count)
        relative_freqs.append(rel_freq)
        density.append(dens)

    return intervals, centers, counts, relative_freqs, density


# 3. Визуализация
# График исходных данных
def plot_data(data):
    plt.figure(figsize=(10, 4))
    plt.plot(range(1, len(data) + 1), data, 'bo-')
    plt.title('График исходных данных')
    plt.xlabel('Номер точки')
    plt.ylabel('Значение')
    plt.grid()
    plt.show()


def plot_polygon(centers, counts):
    plt.plot(centers, counts, 'b-o')
    plt.title('Полигон частот')
    plt.xlabel('Центры интервалов')
    plt.ylabel('Частота')
    plt.grid()
    plt.show()


def plot_histogram(intervals, density):
    for i, (lower, upper) in enumerate(intervals):
        plt.bar(lower, density[i], width=upper - lower, align='edge', alpha=0.5)
    plt.title('Гистограмма плотности частот')
    plt.xlabel('Интервалы')
    plt.ylabel('Плотность частот')
    plt.grid()
    plt.show()


def plot_empirical_function(intervals, relative_freqs):
    cum_freq = 0
    x_points = [intervals[0][0]]
    y_points = [0]

    for i, (lower, upper) in enumerate(intervals):
        cum_freq += relative_freqs[i]
        x_points.extend([lower, upper])
        y_points.extend([y_points[-1], cum_freq])

    plt.step(x_points, y_points, where='post')
    plt.title('Эмпирическая функция распределения')
    plt.xlabel('Значения')
    plt.ylabel('F(x)')
    plt.grid()
    plt.show()


def plot_rasp(centers, sample_mean, sample_variance, counts, relative_freqs, density):
    plt.figure(figsize=(10, 6))

    # Построение полигона частот
    plt.plot(centers, density, 'b-o', label='Полигон частот')

    # Построение нормального распределения (плотности вероятности)
    sigma = np.sqrt(sample_variance)
    x = np.linspace(min(density) - 3 * sigma, max(density) + 3 * sigma, 1000)

    # Нормализация нормального распределения к масштабу частот
    # Умножаем на общее количество элементов и ширину интервала
    n = sum(counts)
    interval_width = centers[1] - centers[0]  # предполагаем равные интервалы
    pdf = norm.pdf(x, sample_mean, sigma) #* n * interval_width

    plt.plot(x, pdf, 'r-', label=f'Плотность распределения нормального закона (μ={sample_mean:.4f}, σ={sigma:.4f})')
    #plt.plot(x, pdf, 'r-', label=f'Плотность распределения нормального закона')

    plt.title('Сравнение полигона с нормальной плотностью')
    plt.xlabel('Значения')
    plt.ylabel('Плотность')
    plt.legend()
    plt.grid()
    plt.show()

    # Расчет MSE между полигоном и теоретической плотностью
    pdf_centers = norm.pdf(centers, sample_mean, sigma)
    mse_pdf = np.mean((relative_freqs - pdf_centers) ** 2)
    print(f'MSE для плотности: {mse_pdf:.4f}')

def plot_teor_func(sample_mean, sample_variance, intervals, relative_freqs):
    plt.figure(figsize=(10, 6))
    #эмпирическая функция
    cum_freq = 0
    x_points = [intervals[0][0]]
    y_points = [0]

    for i, (lower, upper) in enumerate(intervals):
        cum_freq += relative_freqs[i]
        x_points.extend([lower, upper])
        y_points.extend([y_points[-1], cum_freq])

    plt.step(x_points, y_points, where='post', label=f'Эмпирическая функция распределения')
    plt.title('Эмпирическая функция распределения')
    plt.xlabel('Значения')
    plt.ylabel('F(x)')
    #теоретическая функция


    # Вычисляем стандартное отклонение
    sigma = np.sqrt(sample_variance)

    # Создаем диапазон значений x
    x = np.linspace(sample_mean - 4 * sigma, sample_mean + 4 * sigma, 1000)

    # Вычисляем значения CDF (функции распределения)
    cdf = norm.cdf(x, sample_mean, sigma)

    # Строим график
    plt.plot(x+0.5, cdf, 'r-', linewidth=2,
             label=f'Функция распределения (μ={sample_mean:.4f}, σ={sigma:.4f})')

    # Настройки графика
    plt.title('Функция распределения нормального закона')
    plt.xlabel('Значения')
    plt.ylabel('F(x)')
    plt.legend()
    plt.grid(True)
    plt.show()

    # 3. Вычисление MSE между эмпирической и теоретической функциями
    # Создаем интерполяцию эмпирической функции для сравнения в тех же точках

    # Эмпирическая функция как кусочно-постоянная
    emp_func = interp1d(x_points, y_points, kind='previous',
                        bounds_error=False, fill_value=(0, 1))

    # Вычисляем MSE только в области пересечения
    valid_x = x[(x >= min(x_points)) & (x <= max(x_points))]
    mse = np.mean((emp_func(valid_x) - norm.cdf(valid_x, sample_mean, sigma)) ** 2)
    print(f'MSE для теоретической функции распределения: {mse:.4f}')

# 4. Числовые характеристики
def calculate_statistics(data, intervals, centers, counts, relative_freqs, k, n):
    # Выборочное среднее (по интервалам)
    sample_mean = sum(centers[i] * counts[i] for i in range(k)) / n

    # Выборочная дисперсия (по интервалам)
    sample_variance = sum(counts[i] * (centers[i] - sample_mean) ** 2 for i in range(k)) / n

    # Начальные моменты
    moments = [sum(counts[i] * (centers[i] ** m) for i in range(k)) / n for m in range(1, 5)]

    # Центральные моменты
    central_moments = [
        sum(counts[i] * ((centers[i] - sample_mean) ** m) for i in range(k)) / n
        for m in range(1, 5)
    ]

    # Коэффициенты асимметрии и эксцесса
    s = np.sqrt(sample_variance)
    skewness = central_moments[2] / (s ** 3) if s != 0 else 0
    kurtosis = central_moments[3] / (s ** 4) - 3 if s != 0 else 0

    return {
        'sample_mean': sample_mean,
        'sample_variance': sample_variance,
        'moments': moments,
        'central_moments': central_moments,
        'skewness': skewness,
        'kurtosis': kurtosis
    }

def pearson_chi_square_test(intervals, counts, sample_mean, sample_variance, n, k, alpha=0.05):
    sigma = np.sqrt(sample_variance)
    p = []  # вероятности попадания в интервал при H0

    for i, (a_i, b_i) in enumerate(intervals):
        if i == 0:
            p_i = norm.cdf((b_i - sample_mean) / sigma)
        elif i == k - 1:
            p_i = 1 - norm.cdf((a_i - sample_mean) / sigma)
        else:
            p_i = norm.cdf((b_i - sample_mean) / sigma) - norm.cdf((a_i - sample_mean) / sigma)
        p.append(p_i)

    expected_counts = [n * p_i for p_i in p]
    rho = sum(((counts[i] - expected_counts[i]) ** 2) / expected_counts[i] for i in range(k))
    l = 2  # число параметров (μ, σ)
    df = k - l - 1
    critical_value = chi2.ppf(1 - alpha, df)
    accept_H0 = rho < critical_value

    return {
        'rho': rho,
        'critical_value': critical_value,
        'degrees_of_freedom': df,
        'accept_H0': accept_H0
    }
# Основная программа
filename = 'data.txt'
data = read_data(filename)
n = len(data)
k = calculate_k(n)  # Количество интервалов
print("Количество интервалов: ", k)

intervals, centers, counts, relative_freqs, density = group_data(data, k)

# 2. Вывод таблицы
print("Интервалы\tЦентры\tЧисло элементов\tОтн. частоты\tПлотность")
for i in range(k):
    print(
        f"[{intervals[i][0]:.2f}, {intervals[i][1]:.2f})\t{centers[i]:.2f}\t{counts[i]}       \t{relative_freqs[i]:.4f}        \t{density[i]:.4f}")

# 3. Построение графиков
plot_data(data)
plot_polygon(centers, counts)
plot_histogram(intervals, density)
plot_empirical_function(intervals, relative_freqs)

print("===================")
print("len = ", len(data))
print("===================")

# 4. Вычисление характеристик
stats = calculate_statistics(data, intervals, centers, counts, relative_freqs, k, n)


plot_rasp(centers, stats['sample_mean'], stats['sample_variance'], counts, relative_freqs, density)

plot_teor_func(stats['sample_mean'], stats['sample_variance'], intervals, relative_freqs)
print("\nЧисловые характеристики:")
print(f"Выборочное среднее: {stats['sample_mean']:.4f}")
print(f"Выборочная дисперсия: {stats['sample_variance']:.4f}")
print("Начальные моменты:")
for i, m in enumerate(stats['moments'], 1):
    print(f"  M_{i}: {m:.4f}")
print("Центральные моменты:")
for i, m in enumerate(stats['central_moments'], 1):
    print(f"  μ_{i}: {m:.4f}")
print(f"Коэффициент асимметрии: {stats['skewness']:.4f}")
print(f"Коэффициент эксцесса: {stats['kurtosis']:.4f}")

# 5. Проверка гипотезы о нормальности распределения
result = pearson_chi_square_test(intervals, counts, stats['sample_mean'], stats['sample_variance'], n, k)

print("\nПроверка гипотезы:")
print(f"Рассчитанное значение ρ: {result['rho']:.4f}")
print(f"Критическое значение χ²({result['degrees_of_freedom']}): {result['critical_value']:.4f}")
if result['accept_H0']:
    print("Гипотеза H₀ принимается: выборка соответствует нормальному распределению.")
else:
    print("Гипотеза H₀ отвергается: выборка НЕ соответствует нормальному распределению.")
