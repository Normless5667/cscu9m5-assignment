# CSCU9M5 ML 作业 · 执行计划

数据：`C:\Users\33239\Downloads\urbandata.csv`（456 行 × 12 列）

分工：**大肥鱼出计划与实验矩阵**（这一份）／**Gemini 写海报文字**／**你跑代码**。

> 政策提醒一句：这门课只允许 "AI Planning"。计划、思路讨论没问题；海报正文最后要能用你自己的话讲清每一处，否则过不了学术诚信那关。

---

## 一、数据是长什么样的（已实测）

```
456 行，11 个特征 + failure
failure: 0 = 288，1 = 168（37% 故障，比例健康，不用过采样）
缺失：structural_mass_ratio 1、recent_precipitation 2、infrastructure_age 4、
      vibration_exposure 1、moisture_stress 3，其余 0
```

**三个已经看出来的点，海报里各占一段：**

| 现象 | 数值 | 用途 |
|---|---|---|
| `material_flexibility` 有孤立离群值 | 均值 32.6、75 分位 34.0、**最大 91.2** | 第 4 项「直方图发现错误」的现成例子 |
| `inspector_id` 是标识符 | 取值 1–11，是检验员编号 | 第 3 项「一个选择的后果」：当数值处理等于说 11 号比 1 号大 10 倍 |
| `vibration_exposure` 几乎没方差 | 均值 4.96、标准差 0.08、范围 4.74–5.25 | 第 7 项「洞察」：模型多半用不上它 |

---

## 二、数据划分

**分层抽样，按 `failure` 分层**，比例 70 / 15 / 15。

```python
from sklearn.model_selection import train_test_split

X_train, X_tmp, y_train, y_tmp = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(
    X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=42)
```

得到大约 319 / 68 / 69。**测试集只在最后用一次**，调参全程不碰它。

---

## 三、预处理（按顺序做，别乱）

1. **丢弃 `inspector_id`**。它是编号，不是度量。理由写进海报第 3 项。
2. **缺失值**：数值列用**训练集中位数**填；分类列用众数。注意用训练集统计量，别用全体。
3. **离群值**：`material_flexibility` 超过 40 的截断到 40。直方图前后各存一张，给第 4 项用。
4. **分类变量 one-hot**：`inspection_season`（4 类）、`inspection_window`（4 类）→ 8 个哑变量。
5. **标准化**：逻辑回归和神经网络用 `StandardScaler`；决策树不需要，但统一套 pipeline 更省事。
6. 全部塞进 `sklearn.pipeline.Pipeline`，避免验证集信息泄漏到训练集。

---

## 四、实验矩阵（40 分就在这张表）

每个模型至少试 **6 组**，全部记录验证集结果。

### 逻辑回归

| 组 | C | penalty | solver | 记录 |
|---|---|---|---|---|
| LR-1 | 0.01 | l2 | lbfgs | |
| LR-2 | 0.1 | l2 | lbfgs | |
| LR-3 | 1 | l2 | lbfgs | |
| LR-4 | 10 | l2 | lbfgs | |
| LR-5 | 1 | l1 | liblinear | |
| LR-6 | 0.1 | l1 | liblinear | |

### 决策树

| 组 | max_depth | min_samples_leaf | ccp_alpha | 记录 |
|---|---|---|---|---|
| DT-1 | 3 | 5 | 0 | |
| DT-2 | 5 | 5 | 0 | |
| DT-3 | 7 | 2 | 0 | |
| DT-4 | None | 1 | 0 | |
| DT-5 | 5 | 10 | 0 | |
| DT-6 | 5 | 5 | 0.01 | |

### 神经网络

| 组 | hidden_layer_sizes | alpha | learning_rate_init | early_stopping | 记录 |
|---|---|---|---|---|---|
| NN-1 | (8,) | 1e-4 | 0.001 | True | |
| NN-2 | (16, 8) | 1e-4 | 0.001 | True | |
| NN-3 | (16, 8) | 1e-3 | 0.001 | True | |
| NN-4 | (32, 16) | 1e-4 | 0.001 | True | |
| NN-5 | (32, 16) | 1e-3 | 0.01 | True | |
| NN-6 | (64, 32) | 1e-4 | 0.001 | True | |

**每组记四个数**：accuracy、precision、recall、**F1**、**ROC-AUC**（五个）。

---

## 五、指标为什么用这些（必须写一句）

类别比是 63:37，**accuracy 会骗人**——全猜 0 也有 63%。
所以主指标用 **F1 和 ROC-AUC**，accuracy 只作参考。这句话直接进海报第 5 项。

---

## 六、最终模型

1. 选验证集 F1 最高的那一组。
2. **用 train + val 重新训练**（这步很多人漏），超参数保持不变。
3. 在 **test** 上预测一次，出：
   - 混淆矩阵（2×2，标上数字）
   - 五个指标
4. 混淆矩阵要能说出话：**假阳性是什么代价**（预报故障白忙一场）vs **假阴性是什么代价**（漏报导致停水停电）。这句进第 6 项。

---

## 七、洞察（15 分）

三个已经想好的角度，写起来不费劲：

1. **哪个特征最有用**——逻辑回归看系数绝对值、树看 `feature_importances_`、神经网络看 permutation importance。三种方法对比，如果都指向同两个特征，那就有说服力。
2. **模型有没有偏见**——按 `inspector_id` 分组看预测准确率。如果某个检验员的数据明显更容易/更难预测，那是数据采集的问题，值得写。
3. **可解释性**——逻辑回归能直接解释「每增加一年基础设施年龄，故障几率涨多少」；神经网络不能。这就是选最终模型的理由之一。

---

## 八、海报填写对照表

| 海报栏目 | 用哪一步的结果 |
|---|---|
| ① 方法 10 分 | 第二、三、四节的流程 + 划分比例 |
| ② 数据理解 10 分 | 第一节的表 + `inspector_id` 和 `vibration_exposure` 两条 |
| ③ 数据清洗 10 分 | `material_flexibility` 直方图前后对比 |
| ④ 建模 40 分 | 第四节那张大表（18 行） |
| ⑤ 结果 10 分 | 第六节的混淆矩阵 + 五个指标 |
| ⑥ 洞察 15 分 | 第七节三条 |
| ⑦ 参考文献 5 分 | sklearn 文档、原始论文（Breiman 2001、LeCun 2015） |

---

## 九、跑之前先确认

```python
python -c "import sklearn, pandas, matplotlib; print(sklearn.__version__)"
```

没有就 `pip install scikit-learn pandas matplotlib`。

---

## 十、给 Gemini 的提示词（直接复制）

```
写一份 A3 海报的文字内容，课程是 CSCU9M5 Introduction to Machine Learning。
主题：Urban Infrastructure Failure Risk，用 logistic regression / decision tree / neural network
预测城市基础设施是否故障（0/1）。

数据事实（不要改这些数字）：
456 个样本，11 个特征，failure 正例 37%（168/456）。
缺失值：structural_mass_ratio 1 个、recent_precipitation 2 个、infrastructure_age 4 个、
vibration_exposure 1 个、moisture_stress 3 个。
material_flexibility 均值 32.6、75 分位 34.0、最大 91.2（孤立离群值）。
inspector_id 是检验员编号 1-11，属于标识符。
vibration_exposure 均值 4.96、标准差 0.08，几乎没有方差。
数据划分 70/15/15 分层抽样。

请按这七个部分写，每部分控制在海报一个版块的长度：
1. Project Methodology
2. Data Understanding（用表格描述每个变量按 numeric/categorical 处理，并说明 inspector_id 当数值处理会有什么后果）
3. Data Preparation（描述用直方图发现 material_flexibility 离群值并截断的过程）
4. Modelling（说明试过哪些超参数、为什么选最终那组、用什么指标）
5. Results and Errors（解释混淆矩阵里假阳性和假阴性的实际代价）
6. Insights（哪个特征在驱动预测、模型有没有偏见、可解释性）
7. References（3-5 条真实的学术引用）

要求：
- 英文，学术海报口吻，不要 bullet 堆砌，每段 3-6 句
- 不要写姓名，只留「Student ID: 30068298」占位
- 每部分开头用一句话点明结论
- 具体数值留空写成 [__]，我会跑完实验填进去
```
