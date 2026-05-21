"""
==============================================================
Early Stage Diabetes Risk Prediction
Feature Selection: Genetic Algorithm (GA) & Binary PSO
Dataset: UCI ML Repository - diabetes_data_upload.csv
==============================================================
"""

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import confusion_matrix, accuracy_score
from sklearn.model_selection import KFold
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# 超參數設定（可在此統一調整）
# ─────────────────────────────────────────────
ALPHA        = 0.9      # Fitness 公式中準確度的權重
N_FEATURES   = 16       # 特徵總數

# GA 參數
GA_POP_SIZE  = 30       # 族群大小
GA_MAX_GEN   = 100      # 最大代數
GA_CROSS_RATE = 0.8     # 交配率
GA_MUT_RATE  = 0.05     # 突變率

# PSO 參數
PSO_N_PARTICLES = 30    # 粒子數量
PSO_MAX_ITER    = 100   # 最大迭代次數
PSO_W           = 0.7   # 慣性權重
PSO_C1          = 1.5   # 個體學習因子
PSO_C2          = 1.5   # 群體學習因子
PSO_V_MAX       = 6.0   # 速度上限（防止 sigmoid 飽和）

# Part II 參數
N_REPEATS = 10          # 外層重複次數
N_FOLDS   = 5           # K-Fold 折數

# 隨機種子（可設 None 讓每次結果不同）
RANDOM_SEED = 42


# ==============================================================
# 第一階段：資料預處理
# ==============================================================
def load_and_preprocess(filepath="diabetes_data_upload.csv"):
    df = pd.read_csv(filepath)

    # Yes/No → 1/0
    binary_cols = [c for c in df.columns
                   if c not in ('Age', 'Gender', 'class')]
    for col in binary_cols:
        df[col] = df[col].map({'Yes': 1, 'No': 0})

    # Gender: Male/Female → 1/0
    df['Gender'] = df['Gender'].map({'Male': 1, 'Female': 0})

    # Class: Positive/Negative → 1/0
    df['class'] = df['class'].map({'Positive': 1, 'Negative': 0})

    # Age: Min-Max 正規化到 [0, 1]
    scaler = MinMaxScaler()
    df['Age'] = scaler.fit_transform(df[['Age']])

    # 分離特徵與標籤
    feature_cols = [c for c in df.columns if c != 'class']
    X = df[feature_cols].values.astype(float)
    y = df['class'].values.astype(int)

    print(f"[預處理完成] 資料形狀: X={X.shape}, y={y.shape}")
    print(f"特徵欄位: {feature_cols}\n")
    return X, y, feature_cols


# ==============================================================
# 第二階段：適應度函數（GA 與 PSO 共用）
# ==============================================================
def get_classifier():
    """基底分類器：KNN (k=5)"""
    return KNeighborsClassifier(n_neighbors=5)


def fitness_function(mask, X_train, y_train, alpha=ALPHA):
    """
    mask: 長度為 16 的 0/1 陣列
    回傳: Fitness 值（越大越好）
    """
    selected = np.where(mask == 1)[0]
    n_selected = len(selected)

    # 若全部特徵都未被選，給最低分
    if n_selected == 0:
        return 0.0

    X_sel = X_train[:, selected]
    clf = get_classifier()
    clf.fit(X_sel, y_train)
    acc = accuracy_score(y_train, clf.predict(X_sel))

    fitness = alpha * acc + (1 - alpha) * (1 - n_selected / N_FEATURES)
    return fitness


# ==============================================================
# 方法 A：基因演算法 (GA)
# ==============================================================
def tournament_selection(population, fitnesses, k=3):
    """競賽選拔法，從族群中選出一個優勝者"""
    indices = np.random.choice(len(population), k, replace=False)
    best_idx = indices[np.argmax(fitnesses[indices])]
    return population[best_idx].copy()


def single_point_crossover(parent1, parent2):
    """單點交配"""
    if np.random.rand() > GA_CROSS_RATE:
        return parent1.copy(), parent2.copy()
    point = np.random.randint(1, N_FEATURES)
    child1 = np.concatenate([parent1[:point], parent2[point:]])
    child2 = np.concatenate([parent2[:point], parent1[point:]])
    return child1, child2


def mutate(chromosome, mut_rate=GA_MUT_RATE):
    """位元突變"""
    for i in range(N_FEATURES):
        if np.random.rand() < mut_rate:
            chromosome[i] = 1 - chromosome[i]
    return chromosome


def run_ga(X_train, y_train, verbose=False):
    """
    執行遺傳演算法，回傳最佳特徵遮罩
    """
    np.random.seed(None)  # 每次獨立隨機

    # 初始化族群
    population = np.random.randint(0, 2, (GA_POP_SIZE, N_FEATURES))
    best_mask = None
    best_fitness = -1.0

    for gen in range(GA_MAX_GEN):
        # 評估
        fitnesses = np.array([fitness_function(ind, X_train, y_train)
                               for ind in population])

        # 記錄全域最佳
        gen_best_idx = np.argmax(fitnesses)
        if fitnesses[gen_best_idx] > best_fitness:
            best_fitness = fitnesses[gen_best_idx]
            best_mask = population[gen_best_idx].copy()

        if verbose and (gen + 1) % 20 == 0:
            print(f"  GA Gen {gen+1:3d} | Best Fitness: {best_fitness:.4f} "
                  f"| Features: {best_mask.sum()}")

        # 建立新族群（菁英保留：直接複製最佳個體）
        new_pop = [best_mask.copy()]

        while len(new_pop) < GA_POP_SIZE:
            p1 = tournament_selection(population, fitnesses)
            p2 = tournament_selection(population, fitnesses)
            c1, c2 = single_point_crossover(p1, p2)
            c1 = mutate(c1)
            c2 = mutate(c2)
            new_pop.append(c1)
            if len(new_pop) < GA_POP_SIZE:
                new_pop.append(c2)

        population = np.array(new_pop)

    return best_mask, best_fitness


# ==============================================================
# 方法 B：二元粒子群最佳化 (Binary PSO)
# ==============================================================
def sigmoid(v):
    """Sigmoid 函數，對速度做截斷避免數值溢位"""
    v = np.clip(v, -PSO_V_MAX, PSO_V_MAX)
    return 1.0 / (1.0 + np.exp(-v))


def run_bpso(X_train, y_train, verbose=False):
    """
    執行二元 PSO，回傳最佳特徵遮罩
    """
    np.random.seed(None)

    # 初始化位置（0/1）與速度（連續值）
    X_pos = np.random.randint(0, 2, (PSO_N_PARTICLES, N_FEATURES)).astype(float)
    V_vel = np.random.uniform(-1, 1, (PSO_N_PARTICLES, N_FEATURES))

    # 個體最佳
    pbest_pos = X_pos.copy()
    pbest_fit = np.array([fitness_function(pbest_pos[i], X_train, y_train)
                          for i in range(PSO_N_PARTICLES)])

    # 群體最佳
    gbest_idx = np.argmax(pbest_fit)
    gbest_pos = pbest_pos[gbest_idx].copy()
    gbest_fit = pbest_fit[gbest_idx]

    for it in range(PSO_MAX_ITER):
        r1 = np.random.rand(PSO_N_PARTICLES, N_FEATURES)
        r2 = np.random.rand(PSO_N_PARTICLES, N_FEATURES)

        # 速度更新
        V_vel = (PSO_W * V_vel
                 + PSO_C1 * r1 * (pbest_pos - X_pos)
                 + PSO_C2 * r2 * (gbest_pos - X_pos))

        # 位置更新（二元化）
        prob = sigmoid(V_vel)
        rand_mat = np.random.rand(PSO_N_PARTICLES, N_FEATURES)
        X_pos = (rand_mat < prob).astype(float)

        # 評估與更新最佳
        for i in range(PSO_N_PARTICLES):
            fit = fitness_function(X_pos[i], X_train, y_train)
            if fit > pbest_fit[i]:
                pbest_fit[i] = fit
                pbest_pos[i] = X_pos[i].copy()
            if fit > gbest_fit:
                gbest_fit = fit
                gbest_pos = X_pos[i].copy()

        if verbose and (it + 1) % 20 == 0:
            print(f"  PSO Iter {it+1:3d} | Best Fitness: {gbest_fit:.4f} "
                  f"| Features: {int(gbest_pos.sum())}")

    return gbest_pos.astype(int), gbest_fit


# ==============================================================
# 工具函數：計算混淆矩陣指標
# ==============================================================
def compute_metrics(y_true, y_pred):
    """
    回傳 dict: accuracy, sensitivity, specificity, precision, f_measure
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    accuracy    = (tp + tn) / (tp + tn + fp + fn)
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0   # Recall
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    precision   = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f_measure   = (2 * precision * sensitivity / (precision + sensitivity)
                   if (precision + sensitivity) > 0 else 0.0)

    return dict(accuracy=accuracy, sensitivity=sensitivity,
                specificity=specificity, precision=precision,
                f_measure=f_measure)


def evaluate_mask(mask, X_train, y_train, X_test, y_test):
    """用已選特徵訓練並評估，回傳指標"""
    selected = np.where(mask == 1)[0]
    if len(selected) == 0:
        return {k: 0.0 for k in
                ('accuracy','sensitivity','specificity','precision','f_measure')}
    clf = get_classifier()
    clf.fit(X_train[:, selected], y_train)
    y_pred = clf.predict(X_test[:, selected])
    return compute_metrics(y_test, y_pred)


def print_metrics(metrics, title=""):
    if title:
        print(f"\n  {'─'*40}")
        print(f"  {title}")
        print(f"  {'─'*40}")
    for k, v in metrics.items():
        print(f"    {k:<14}: {v:.4f}")


# ==============================================================
# 全特徵 Baseline
# ==============================================================
def run_baseline(X, y, feature_cols):
    print("=" * 60)
    print("Baseline：全特徵（16 個）分類結果")
    print("=" * 60)
    clf = get_classifier()
    clf.fit(X, y)
    y_pred = clf.predict(X)
    m = compute_metrics(y, y_pred)
    print_metrics(m, "Baseline (全 520 筆, 16 特徵)")
    return m


# ==============================================================
# Part I：全數據訓練與測試
# ==============================================================
def run_part1(X, y, feature_cols):
    print("\n" + "=" * 60)
    print("Part I：全數據（520 筆）作為訓練與測試集")
    print("=" * 60)

    results = {}
    for algo_name, algo_fn in [("GA", run_ga), ("Binary PSO", run_bpso)]:
        print(f"\n▶ 執行 {algo_name} 特徵選取中（verbose=True 顯示進度）...")
        best_mask, best_fit = algo_fn(X, y, verbose=True)

        selected_names = [feature_cols[i] for i in range(N_FEATURES)
                          if best_mask[i] == 1]
        print(f"\n  最佳 Fitness : {best_fit:.4f}")
        print(f"  選取特徵數  : {len(selected_names)}")
        print(f"  選取特徵    : {selected_names}")

        metrics = evaluate_mask(best_mask, X, y, X, y)
        print_metrics(metrics, f"{algo_name} — Part I 混淆矩陣指標")
        results[algo_name] = {"mask": best_mask, "metrics": metrics,
                              "features": selected_names}

    return results


# ==============================================================
# Part II：10 次 5-Fold 交叉驗證
# ==============================================================
def run_part2(X, y, feature_cols):
    print("\n" + "=" * 60)
    print("Part II：10 × 5-Fold 交叉驗證")
    print("=" * 60)

    algo_configs = [("GA", run_ga), ("Binary PSO", run_bpso)]
    all_results = {}

    for algo_name, algo_fn in algo_configs:
        print(f"\n{'─'*60}")
        print(f"[{algo_name}] 開始執行 {N_REPEATS} × {N_FOLDS}-Fold CV ...")
        train_accs, test_accs = [], []

        for repeat in range(1, N_REPEATS + 1):
            # 外層：打亂資料
            perm = np.random.permutation(len(y))
            X_shuf, y_shuf = X[perm], y[perm]

            kf = KFold(n_splits=N_FOLDS, shuffle=False)

            for fold_idx, (train_idx, test_idx) in \
                    enumerate(kf.split(X_shuf), start=1):

                X_tr, y_tr = X_shuf[train_idx], y_shuf[train_idx]
                X_te, y_te = X_shuf[test_idx],  y_shuf[test_idx]

                # 演算法只看 Training Data
                best_mask, _ = algo_fn(X_tr, y_tr, verbose=False)

                # Training accuracy
                tr_metrics = evaluate_mask(best_mask, X_tr, y_tr, X_tr, y_tr)
                # Testing accuracy
                te_metrics = evaluate_mask(best_mask, X_tr, y_tr, X_te, y_te)

                train_accs.append(tr_metrics['accuracy'])
                test_accs.append(te_metrics['accuracy'])

                print(f"  Repeat {repeat:2d} | Fold {fold_idx} "
                      f"| Train Acc={tr_metrics['accuracy']:.4f} "
                      f"| Test Acc={te_metrics['accuracy']:.4f} "
                      f"| Features={int(best_mask.sum())}")

        train_accs = np.array(train_accs)
        test_accs  = np.array(test_accs)

        print(f"\n  [{algo_name}] 統計結果（共 {N_REPEATS*N_FOLDS} 次）")
        print(f"  {'─'*40}")
        print(f"  Training Accuracy : Mean={train_accs.mean():.4f}  "
              f"SD={train_accs.std():.4f}")
        print(f"  Testing  Accuracy : Mean={test_accs.mean():.4f}  "
              f"SD={test_accs.std():.4f}")

        all_results[algo_name] = {
            "train_mean": train_accs.mean(), "train_std": train_accs.std(),
            "test_mean":  test_accs.mean(),  "test_std":  test_accs.std(),
        }

    return all_results


# ==============================================================
# 問題討論輸出
# ==============================================================
def print_discussion(part1_results, part2_results, baseline_metrics):
    print("\n" + "=" * 60)
    print("問題討論 (Discussion)")
    print("=" * 60)

    print("""根據 GA 與 Binary PSO 的篩選結果：""")

    for algo, res in part1_results.items():
        n = len(res['features'])
        acc = res['metrics']['accuracy']
        print(f"  - {algo:<12}: 選取 {n}/16 個特徵，Accuracy = {acc:.4f}")

    baseline_acc = baseline_metrics['accuracy']
    print(f"  - Baseline   : 使用 16/16 個特徵，Accuracy = {baseline_acc:.4f}")

    print("""本實驗在 2^16 = 65536 種組合空間中，透過演算法有效搜索：""")

    for algo, res in part2_results.items():
        print(f"  - {algo:<12}: "
              f"Test Mean={res['test_mean']:.4f}  SD={res['test_std']:.4f}")

    print(f"  - Baseline   : Accuracy = {baseline_acc:.4f}")


# ==============================================================
# 主程式入口
# ==============================================================
if __name__ == "__main__":
    np.random.seed(RANDOM_SEED)

    print("=" * 60)
    print(" 糖尿病風險預測 — 特徵選取實驗")
    print(" 演算法：GA + Binary PSO | 分類器：KNN (k=5)")
    print("=" * 60)

    # ── 載入與預處理 ──────────────────────────────────────────
    X, y, feature_cols = load_and_preprocess("diabetes_data_upload.csv")

    # ── Baseline ──────────────────────────────────────────────
    baseline_metrics = run_baseline(X, y, feature_cols)

    # ── Part I ────────────────────────────────────────────────
    part1_results = run_part1(X, y, feature_cols)

    # ── Part II ───────────────────────────────────────────────
    part2_results = run_part2(X, y, feature_cols)

    # ── 問題討論 ──────────────────────────────────────────────
    print_discussion(part1_results, part2_results, baseline_metrics)

    print("\n所有實驗完成！")
