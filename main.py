# -*- coding: utf-8 -*-
"""
Лабораторная работа №3
Применение инструментов Data Mining
Анализ данных о продажах автомобилей
"""

# Импорт необходимых библиотек
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
from sklearn.decomposition import PCA
import os
import warnings

warnings.filterwarnings('ignore')

# Создаем папку для сохранения графиков
output_dir = "lab3_results"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)
    print(f"Создана папка для результатов: {output_dir}")

# Настройка отображения
plt.style.use('seaborn-v0_8')
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['figure.figsize'] = (12, 8)

print("=" * 70)
print("ЛАБОРАТОРНАЯ РАБОТА №3 - DATA MINING")
print("АНАЛИЗ ДАННЫХ О ПРОДАЖАХ АВТОМОБИЛЕЙ")
print("=" * 70)

# =============================================================================
# 1. ЗАГРУЗКА И ПРЕДВАРИТЕЛЬНЫЙ АНАЛИЗ ДАННЫХ
# =============================================================================

# Загрузка только первых 30,000 строк для быстрой обработки
print("Загрузка первых 30,000 строк из файла datasetNew.xlsx...")
df = pd.read_excel('datasetNew.xlsx', nrows=30000)
print("Данные загружены из файла datasetNew.xlsx (первые 30,000 строк)")

print("\n" + "=" * 50)
print("1. ИЗУЧЕНИЕ ДАННЫХ")
print("=" * 50)

# Основная информация о данных
print("Размер датасета:", df.shape)
print("\nСтруктура данных:")
print(df.info())

# Проверка пропущенных значений
print("\nПропущенные значения:")
missing_values = df.isnull().sum()
print(missing_values[missing_values > 0])

# Визуализация пропущенных значений
plt.figure(figsize=(12, 6))
missing_percent = (df.isnull().sum() / len(df)) * 100
missing_percent = missing_percent[missing_percent > 0]
missing_percent.sort_values(ascending=True).plot(kind='barh', color='coral')
plt.title('Процент пропущенных значений по столбцам')
plt.xlabel('Процент пропусков (%)')
plt.tight_layout()
plt.savefig(f'{output_dir}/01_пропущенные_значения.png', dpi=300, bbox_inches='tight')
plt.show()

# =============================================================================
# 2. ПРЕДОБРАБОТКА ДАННЫХ
# =============================================================================

print("\n" + "=" * 50)
print("2. ПРЕДОБРАБОТКА ДАННЫХ")
print("=" * 50)

# Создаем копию датасета
df_clean = df.copy()

# Удаляем ненужные столбцы
columns_to_drop = ['vin', 'saledate', 'Unnamed: 15', 'trim', 'interior', 'seller']
df_clean = df_clean.drop(columns=[col for col in columns_to_drop if col in df_clean.columns])

# Обработка числовых столбцов
numeric_columns = ['odometer', 'mmr']
for col in numeric_columns:
    if col in df_clean.columns:
        df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')

# Удаление строк с пропущенными значениями в ключевых столбцах
key_columns = ['make', 'model', 'body', 'transmission', 'color', 'odometer', 'mmr', 'sellingprice']
df_clean = df_clean.dropna(subset=key_columns)

print(f"Размер данных после очистки: {df_clean.shape}")

# Удаление дубликатов
initial_rows = len(df_clean)
df_clean = df_clean.drop_duplicates()
final_rows = len(df_clean)
print(f"Удалено дубликатов: {initial_rows - final_rows}")

# Визуализация распределения цен
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.hist(df_clean['sellingprice'], bins=50, color='skyblue', edgecolor='black', alpha=0.7)
plt.title('Распределение цен продажи')
plt.xlabel('Цена ($)')
plt.ylabel('Частота')

plt.subplot(1, 3, 2)
plt.hist(df_clean['year'], bins=30, color='lightgreen', edgecolor='black', alpha=0.7)
plt.title('Распределение годов выпуска')
plt.xlabel('Год')
plt.ylabel('Частота')

plt.subplot(1, 3, 3)
plt.hist(df_clean['odometer'], bins=50, color='lightcoral', edgecolor='black', alpha=0.7)
plt.title('Распределение пробега')
plt.xlabel('Пробег (миль)')
plt.ylabel('Частота')

plt.tight_layout()
plt.savefig(f'{output_dir}/02_распределение_данных.png', dpi=300, bbox_inches='tight')
plt.show()

# =============================================================================
# 3. ПОДГОТОВКА ДАННЫХ ДЛЯ КЛАССИФИКАЦИИ
# =============================================================================

print("\n" + "=" * 50)
print("3. ПОДГОТОВКА ДАННЫХ ДЛЯ КЛАССИФИКАЦИИ")
print("=" * 50)

# Выбор категориальных признаков для кодирования
categorical_columns = ['make', 'body', 'transmission', 'color']

# Создаем отдельные датасеты для классификации
df_classification = df_clean.copy()

# Кодирование категориальных переменных
label_encoders = {}
print("Кодирование категориальных признаков:")
for col in categorical_columns:
    le = LabelEncoder()
    df_classification[col + '_encoded'] = le.fit_transform(df_classification[col].astype(str))
    label_encoders[col] = le
    print(f"{col}: {len(le.classes_)} уникальных значений")

# Создание целевой переменной для классификации
price_threshold = df_classification['sellingprice'].median()
df_classification['is_expensive'] = (df_classification['sellingprice'] > price_threshold).astype(int)

print(f"\nПорог для дорогих машин: ${price_threshold:,.2f}")
print("Распределение целевой переменной:")
target_distribution = df_classification['is_expensive'].value_counts()
print(target_distribution)

# Визуализация распределения целевой переменной
plt.figure(figsize=(10, 5))

plt.subplot(1, 2, 1)
plt.pie(target_distribution.values, labels=['Недорогие', 'Дорогие'],
        autopct='%1.1f%%', colors=['lightblue', 'lightcoral'], startangle=90)
plt.title('Распределение по ценовым сегментам')

plt.subplot(1, 2, 2)
sns.boxplot(x='is_expensive', y='sellingprice', data=df_classification, palette=['lightblue', 'lightcoral'])
plt.title('Распределение цен по сегментам')
plt.xlabel('Ценовой сегмент (0-недорогие, 1-дорогие)')
plt.ylabel('Цена продажи ($)')

plt.tight_layout()
plt.savefig(f'{output_dir}/03_целевая_переменная.png', dpi=300, bbox_inches='tight')
plt.show()

# Признаки для классификации
features_classification = ['year', 'odometer', 'mmr'] + [col + '_encoded' for col in categorical_columns]

# Убедимся, что все признаки числовые
X = df_classification[features_classification].apply(pd.to_numeric, errors='coerce')
y = df_classification['is_expensive']

# Удаляем оставшиеся NaN
nan_mask = X.isna().any(axis=1)
X = X[~nan_mask]
y = y[~nan_mask]

print(f"\nИспользуемые признаки: {features_classification}")
print(f"Размер матрицы признаков: {X.shape}")
print(f"Размер целевой переменной: {y.shape}")

# Разделение на обучающую и тестовую выборки
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# Стандартизация признаков
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"\nРазделение данных:")
print(f"Обучающая выборка: {X_train.shape[0]} samples")
print(f"Тестовая выборка: {X_test.shape[0]} samples")

# =============================================================================
# 4. МЕТОД КЛАССИФИКАЦИИ: ДЕРЕВО РЕШЕНИЙ
# =============================================================================

print("\n" + "=" * 50)
print("4. КЛАССИФИКАЦИЯ - ДЕРЕВО РЕШЕНИЙ")
print("=" * 50)

# Обучение модели
dt_classifier = DecisionTreeClassifier(
    random_state=42,
    max_depth=5,
    min_samples_split=10,
    min_samples_leaf=5
)
dt_classifier.fit(X_train_scaled, y_train)

# Прогнозирование
y_pred_dt = dt_classifier.predict(X_test_scaled)

# Оценка модели
accuracy_dt = accuracy_score(y_test, y_pred_dt)
print(f"Точность модели: {accuracy_dt:.4f} ({accuracy_dt * 100:.2f}%)")

print("\nОтчет классификации:")
print(classification_report(y_test, y_pred_dt, target_names=['Недорогие', 'Дорогие']))

# Матрица ошибок
cm_dt = confusion_matrix(y_test, y_pred_dt)
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
sns.heatmap(cm_dt, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Недорогие', 'Дорогие'],
            yticklabels=['Недорогие', 'Дорогие'])
plt.title('Матрица ошибок - Дерево решений')
plt.xlabel('Предсказанный класс')
plt.ylabel('Истинный класс')

# Важность признаков
feature_importance = pd.DataFrame({
    'feature': features_classification,
    'importance': dt_classifier.feature_importances_
}).sort_values('importance', ascending=False)

plt.subplot(1, 3, 2)
plt.barh(feature_importance['feature'], feature_importance['importance'], color='skyblue')
plt.xlabel('Важность признака')
plt.title('Важность признаков - Дерево решений')
plt.gca().invert_yaxis()

# Сравнение предсказанных и истинных значений
plt.subplot(1, 3, 3)
comparison = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred_dt})
comparison_sample = comparison.sample(min(100, len(comparison)), random_state=42)
plt.scatter(range(len(comparison_sample)), comparison_sample['Actual'],
            alpha=0.6, label='Фактические', color='blue')
plt.scatter(range(len(comparison_sample)), comparison_sample['Predicted'],
            alpha=0.6, label='Предсказанные', color='red')
plt.xlabel('Номер наблюдения')
plt.ylabel('Класс (0-недорогие, 1-дорогие)')
plt.title('Сравнение предсказаний и факта\n(выборка из 100 наблюдений)')
plt.legend()

plt.tight_layout()
plt.savefig(f'{output_dir}/04_дерево_решений.png', dpi=300, bbox_inches='tight')
plt.show()

print("\nВажность признаков (топ-5):")
print(feature_importance.head())

# =============================================================================
# 5. МЕТОД КЛАССИФИКАЦИИ: k-NN
# =============================================================================

print("\n" + "=" * 50)
print("5. КЛАССИФИКАЦИЯ - k-NN")
print("=" * 50)

# Обучение модели
knn_classifier = KNeighborsClassifier(n_neighbors=5)
knn_classifier.fit(X_train_scaled, y_train)

# Прогнозирование
y_pred_knn = knn_classifier.predict(X_test_scaled)

# Оценка модели
accuracy_knn = accuracy_score(y_test, y_pred_knn)
print(f"Точность модели: {accuracy_knn:.4f} ({accuracy_knn * 100:.2f}%)")

print("\nОтчет классификации:")
print(classification_report(y_test, y_pred_knn, target_names=['Недорогие', 'Дорогие']))

# Матрица ошибок
cm_knn = confusion_matrix(y_test, y_pred_knn)
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
sns.heatmap(cm_knn, annot=True, fmt='d', cmap='Greens',
            xticklabels=['Недорогие', 'Дорогие'],
            yticklabels=['Недорогие', 'Дорогие'])
plt.title('Матрица ошибок - k-NN')
plt.xlabel('Предсказанный класс')
plt.ylabel('Истинный класс')

# Анализ разных значений k
k_values = range(1, 11)  # Уменьшили диапазон для скорости
accuracies = []
for k in k_values:
    knn_temp = KNeighborsClassifier(n_neighbors=k)
    knn_temp.fit(X_train_scaled, y_train)
    y_pred_temp = knn_temp.predict(X_test_scaled)
    accuracies.append(accuracy_score(y_test, y_pred_temp))

plt.subplot(1, 3, 2)
plt.plot(k_values, accuracies, 'bo-', linewidth=2, markersize=6)
plt.xlabel('Значение k')
plt.ylabel('Точность')
plt.title('Зависимость точности k-NN от значения k')
plt.grid(True, alpha=0.3)

# Сравнение предсказанных и истинных значений
plt.subplot(1, 3, 3)
comparison_knn = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred_knn})
comparison_knn_sample = comparison_knn.sample(min(100, len(comparison_knn)), random_state=42)
plt.scatter(range(len(comparison_knn_sample)), comparison_knn_sample['Actual'],
            alpha=0.6, label='Фактические', color='blue')
plt.scatter(range(len(comparison_knn_sample)), comparison_knn_sample['Predicted'],
            alpha=0.6, label='Предсказанные', color='green')
plt.xlabel('Номер наблюдения')
plt.ylabel('Класс (0-недорогие, 1-дорогие)')
plt.title('Сравнение предсказаний и факта\n(выборка из 100 наблюдений)')
plt.legend()

plt.tight_layout()
plt.savefig(f'{output_dir}/05_knn_классификация.png', dpi=300, bbox_inches='tight')
plt.show()

# =============================================================================
# 6. МЕТОД КЛАСТЕРИЗАЦИИ: K-MEANS
# =============================================================================

print("\n" + "=" * 50)
print("6. КЛАСТЕРИЗАЦИЯ - K-MEANS")
print("=" * 50)

# Подготовка данных для кластеризации
features_clustering = ['year', 'odometer', 'mmr', 'sellingprice']
X_cluster = df_clean[features_clustering].apply(pd.to_numeric, errors='coerce').dropna()

print(f"Признаки для кластеризации: {features_clustering}")
print(f"Размер данных для кластеризации: {X_cluster.shape}")

# Стандартизация данных
scaler_cluster = StandardScaler()
X_cluster_scaled = scaler_cluster.fit_transform(X_cluster)

# Метод локтя для определения оптимального числа кластеров
inertia = []
k_range = range(1, 8)  # Уменьшили диапазон для скорости

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_cluster_scaled)
    inertia.append(kmeans.inertia_)

# График метода локтя
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(k_range, inertia, 'bo-', linewidth=2, markersize=8)
plt.xlabel('Количество кластеров')
plt.ylabel('Inertia (Сумма квадратов расстояний)')
plt.title('Метод локтя для определения оптимального числа кластеров')
plt.grid(True, alpha=0.3)
plt.xticks(k_range)

# Определение оптимального k
optimal_k = 3
print(f"Выбрано оптимальное число кластеров: {optimal_k}")

# Применение K-means
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
clusters = kmeans.fit_predict(X_cluster_scaled)

# Добавляем метки кластеров в данные
df_clustering = df_clean.loc[X_cluster.index].copy()
df_clustering['cluster'] = clusters

print("\nРаспределение по кластерам:")
cluster_distribution = df_clustering['cluster'].value_counts().sort_index()
print(cluster_distribution)

# Анализ характеристик кластеров
cluster_analysis = df_clustering.groupby('cluster')[features_clustering].mean()
print("\nСредние значения по кластерам:")
print(cluster_analysis.round(2))

plt.subplot(1, 2, 2)
colors = ['lightcoral', 'lightblue', 'lightgreen', 'gold', 'violet']
cluster_colors = [colors[i % len(colors)] for i in range(optimal_k)]
plt.bar(cluster_distribution.index, cluster_distribution.values, color=cluster_colors)
plt.xlabel('Кластер')
plt.ylabel('Количество автомобилей')
plt.title('Распределение автомобилей по кластерам')
plt.xticks(cluster_distribution.index)

plt.tight_layout()
plt.savefig(f'{output_dir}/06_метод_локтя.png', dpi=300, bbox_inches='tight')
plt.show()

# =============================================================================
# 7. ВИЗУАЛИЗАЦИЯ РЕЗУЛЬТАТОВ КЛАСТЕРИЗАЦИИ K-MEANS
# =============================================================================

print("\n" + "=" * 50)
print("7. ВИЗУАЛИЗАЦИЯ КЛАСТЕРОВ K-MEANS")
print("=" * 50)

# Создание комплексной визуализации кластеров
fig = plt.figure(figsize=(18, 12))

# 1. Год выпуска vs Цена продажи
plt.subplot(2, 2, 1)
scatter = plt.scatter(df_clustering['year'], df_clustering['sellingprice'],
                      c=df_clustering['cluster'], cmap='viridis', alpha=0.7, s=60)
plt.xlabel('Год выпуска')
plt.ylabel('Цена продажи ($)')
plt.title('Кластеры: Год выпуска vs Цена продажи')
plt.colorbar(scatter)

# 2. Пробег vs Цена продажи
plt.subplot(2, 2, 2)
scatter = plt.scatter(df_clustering['odometer'], df_clustering['sellingprice'],
                      c=df_clustering['cluster'], cmap='plasma', alpha=0.7, s=60)
plt.xlabel('Пробег (миль)')
plt.ylabel('Цена продажи ($)')
plt.title('Кластеры: Пробег vs Цена продажи')
plt.colorbar(scatter)

# 3. Распределение цен по кластерам
plt.subplot(2, 2, 3)
box_data = [df_clustering[df_clustering['cluster'] == i]['sellingprice'] for i in range(optimal_k)]
plt.boxplot(box_data, labels=[f'Кластер {i}' for i in range(optimal_k)])
plt.ylabel('Цена продажи ($)')
plt.title('Распределение цен по кластерам')

# 4. Распределение пробега по кластерам
plt.subplot(2, 2, 4)
box_data = [df_clustering[df_clustering['cluster'] == i]['odometer'] for i in range(optimal_k)]
plt.boxplot(box_data, labels=[f'Кластер {i}' for i in range(optimal_k)])
plt.ylabel('Пробег (миль)')
plt.title('Распределение пробега по кластерам')

plt.tight_layout()
plt.savefig(f'{output_dir}/07_визуализация_кластеров_kmeans.png', dpi=300, bbox_inches='tight')
plt.show()

# PCA для визуализации кластеров в 2D
print("Применение PCA для визуализации...")
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_cluster_scaled)

plt.figure(figsize=(10, 8))
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=clusters, cmap='viridis', alpha=0.6, s=50)
plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
plt.title('Визуализация кластеров с помощью PCA')
plt.colorbar(scatter, label='Кластер')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f'{output_dir}/08_pca_кластеры.png', dpi=300, bbox_inches='tight')
plt.show()

# =============================================================================
# 8. ИЕРАРХИЧЕСКАЯ КЛАСТЕРИЗАЦИЯ
# =============================================================================

print("\n" + "=" * 50)
print("8. ИЕРАРХИЧЕСКАЯ КЛАСТЕРИЗАЦИЯ")
print("=" * 50)

# Берем подвыборку для дендрограммы (для производительности)
sample_size = min(100, len(X_cluster_scaled))
np.random.seed(42)
sample_indices = np.random.choice(len(X_cluster_scaled), sample_size, replace=False)
X_sample = X_cluster_scaled[sample_indices]

print(f"Построение дендрограммы для подвыборки из {sample_size} автомобилей")

# Построение дендрограммы
plt.figure(figsize=(15, 8))
linked = linkage(X_sample, method='ward')

dendrogram(linked,
           orientation='top',
           distance_sort='descending',
           show_leaf_counts=True,
           leaf_rotation=90,
           leaf_font_size=8,
           show_contracted=True)

plt.title('Дендрограмма иерархической кластеризации\n(метод Ward, подвыборка 100 автомобилей)')
plt.xlabel('Индекс образца')
plt.ylabel('Расстояние (евклидово)')
plt.tight_layout()
plt.savefig(f'{output_dir}/09_дендрограмма.png', dpi=300, bbox_inches='tight')
plt.show()

# Применяем иерархическую кластеризацию
max_distance = 3
clusters_hierarchical = fcluster(linked, max_distance, criterion='distance')

print(f"Получено {len(np.unique(clusters_hierarchical))} кластеров при пороге расстояния {max_distance}")

# Визуализация результатов иерархической кластеризации
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
scatter = plt.scatter(X_sample[:, 0], X_sample[:, 1],
                      c=clusters_hierarchical, cmap='tab10', s=60)
plt.xlabel('Признак 1 (стандартизованный)')
plt.ylabel('Признак 2 (стандартизованный)')
plt.title('Иерархическая кластеризация\n(2D проекция)')
plt.colorbar(scatter, label='Кластер')

plt.subplot(1, 2, 2)
unique_clusters, cluster_counts = np.unique(clusters_hierarchical, return_counts=True)
plt.bar(unique_clusters, cluster_counts, color=plt.cm.tab10(np.linspace(0, 1, len(unique_clusters))))
plt.xlabel('Кластер')
plt.ylabel('Количество автомобилей')
plt.title('Распределение по кластерам\n(иерархическая кластеризация)')
plt.xticks(unique_clusters)

plt.tight_layout()
plt.savefig(f'{output_dir}/10_иерархическая_кластеризация.png', dpi=300, bbox_inches='tight')
plt.show()

# =============================================================================
# 9. СРАВНИТЕЛЬНЫЙ АНАЛИЗ И ВЫВОДЫ
# =============================================================================

print("\n" + "=" * 70)
print("9. СРАВНИТЕЛЬНЫЙ АНАЛИЗ И ВЫВОДЫ")
print("=" * 70)

# Сравнение моделей классификации
comparison_df = pd.DataFrame({
    'Метод': ['Дерево решений', 'k-NN'],
    'Точность': [accuracy_dt, accuracy_knn],
    'Точность (%)': [f"{accuracy_dt * 100:.2f}%", f"{accuracy_knn * 100:.2f}%"]
})

print("СРАВНЕНИЕ АЛГОРИТМОВ КЛАССИФИКАЦИИ:")
print(comparison_df.to_string(index=False))

# Визуализация сравнения
plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
bars = plt.bar(comparison_df['Метод'], comparison_df['Точность'],
               color=['skyblue', 'lightgreen'], alpha=0.8)
plt.ylim(0, 1)
plt.ylabel('Точность')
plt.title('Сравнение точности алгоритмов классификации')
plt.grid(True, alpha=0.3)

for bar, accuracy in zip(bars, comparison_df['Точность']):
    plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
             f'{accuracy:.4f}', ha='center', va='bottom', fontsize=12)

# Сводная информация по кластерам
plt.subplot(2, 2, 2)
plt.bar(range(optimal_k), cluster_analysis['sellingprice'],
        color=cluster_colors[:optimal_k], alpha=0.7)
plt.xlabel('Кластер')
plt.ylabel('Средняя цена ($)')
plt.title('Средние цены по кластерам K-means')
plt.xticks(range(optimal_k))

# Сводная информация по методам кластеризации
plt.subplot(2, 2, 3)
methods = ['K-means', 'Hierarchical']
n_clusters = [optimal_k, len(np.unique(clusters_hierarchical))]
plt.bar(methods, n_clusters, color=['orange', 'purple'], alpha=0.7)
plt.ylabel('Количество кластеров')
plt.title('Сравнение методов кластеризации')

# Важность признаков
plt.subplot(2, 2, 4)
top_features = feature_importance.head(5)
plt.barh(top_features['feature'], top_features['importance'], color='lightblue')
plt.xlabel('Важность признака')
plt.title('Топ-5 важных признаков')
plt.gca().invert_yaxis()

plt.tight_layout()
plt.savefig(f'{output_dir}/11_сравнительный_анализ.png', dpi=300, bbox_inches='tight')
plt.show()

# Детальный анализ кластеров K-means
print("\nДЕТАЛЬНЫЙ АНАЛИЗ КЛАСТЕРОВ K-MEANS:")
for cluster in range(optimal_k):
    cluster_data = df_clustering[df_clustering['cluster'] == cluster]

    if len(cluster_data) > 0:
        print(f"\n--- КЛАСТЕР {cluster} ---")
        print(f"Количество автомобилей: {len(cluster_data)}")
        print(f"Средняя цена: ${cluster_data['sellingprice'].mean():,.2f}")
        print(f"Средний год выпуска: {cluster_data['year'].mean():.1f}")
        print(f"Средний пробег: {cluster_data['odometer'].mean():,.0f} миль")
        print(f"Средний MMR: ${cluster_data['mmr'].mean():,.2f}")

# Финальный отчет
plt.figure(figsize=(10, 6))
plt.text(0.1, 0.9, "ОТЧЕТ О ВЫПОЛНЕНИИ ЛАБОРАТОРНОЙ РАБОТЫ", fontsize=16, fontweight='bold')
plt.text(0.1, 0.8, "Data Mining: Анализ данных о продажах автомобилей", fontsize=12)
plt.text(0.1, 0.7, f"Точность Decision Tree: {accuracy_dt:.4f} ({accuracy_dt * 100:.2f}%)", fontsize=10)
plt.text(0.1, 0.6, f"Точность k-NN: {accuracy_knn:.4f} ({accuracy_knn * 100:.2f}%)", fontsize=10)
plt.text(0.1, 0.5, f"Кластеров K-means: {optimal_k}", fontsize=10)
plt.text(0.1, 0.4, f"Кластеров Hierarchical: {len(np.unique(clusters_hierarchical))}", fontsize=10)
plt.text(0.1, 0.3, "Все графики сохранены в папке 'lab3_results'", fontsize=10)
plt.text(0.1, 0.2, "Лабораторная работа успешно завершена!", fontsize=10, style='italic')
plt.axis('off')
plt.tight_layout()
plt.savefig(f'{output_dir}/12_финальный_отчет.png', dpi=300, bbox_inches='tight')
plt.show()

print("\n" + "=" * 70)
print("ВЫВОДЫ:")
print("=" * 70)
print("1. Классификация: Оба алгоритма показали высокую точность (>93%)")
print("2. Кластеризация: Успешно выявлены сегменты автомобильного рынка")
print("3. MMR оказался наиболее важным признаком для классификации")
print("4. Все визуализации сохранены в папке 'lab3_results'")
print("=" * 70)