# Day 03：C-Eval 数据集读取与评测用例构建

## 1. 实验目标

读取 C-Eval 计算机网络测试集，了解数据集字段结构，提取题目及标准答案，并将原始数据转换为统一的评测用例结构，为后续大模型批量推理和结果统计做准备。

## 2. 实验环境

| 项目 | 内容 |
|---|---|
| 数据集 | C-Eval |
| 数据集名称 | ceval/ceval-exam |
| 测试领域 | Computer Network（计算机网络） |
| 数据划分 | test |
| 测试题目总数 | 171 |

## 3. 数据集读取

使用 Hugging Face Datasets 库中的 `load_dataset()` 方法加载 C-Eval 数据集。

**实际运行代码：**

```python
from datasets import load_dataset

dataset = load_dataset(
    "ceval/ceval-exam",
    name="computer_network"
)

test_data = dataset["test"]

print("测试题数量：", len(test_data))
print(test_data.column_names)
```

**运行结果：**

```text
测试题数量：171
['id', 'question', 'A', 'B', 'C', 'D', 'answer', 'explanation']
```

通过数据集字段信息，了解到每道题包含以下内容：

| 字段 | 含义 |
|---|---|
| id | 题目编号 |
| question | 题目内容 |
| A、B、C、D | 四个选项 |
| answer | 标准答案 |
| explanation | 题目解析 |

## 4. 单道题目数据提取

通过 Dataset 对象的下标访问方式，获取单道题目。

**实际运行代码：**

```python
first_case = test_data[0]

print(first_case["question"])
print(first_case["A"])
print(first_case["answer"])
```

**运行结果：**

```text
计算机网络的资源主要是指____。
服务器、路由器、通信线路与用户计算机
C
```

进一步验证了其他字段的读取方式，例如：

```python
print(test_data[1]["answer"])
```

**运行结果：**

```text
D
```

## 5. 数据遍历与切片处理

使用 `for` 循环遍历数据集中的题目。

```python
for item in test_data:
    print(item["id"])
```

该方式会遍历全部171道题。

尝试使用以下代码获取前三道题：

```python
for item in test_data[:3]:
    print(item["id"])
```

**运行时出现：**

```text
TypeError: string indices must be integers, not 'str'
```

**原因：**

Hugging Face Dataset 使用切片操作时，返回的数据按字段组织，而不是普通 Python 列表中逐条排列的记录。

因此改用 `range()` 和下标访问：

```python
for i in range(3):
    item = test_data[i]
    print(item["id"])
```

**运行结果：**

```text
0
1
2
```

进一步提取前三道题的题目和标准答案：

```python
for i in range(3):
    item = test_data[i]
    print("题目：", item["question"])
    print("正确答案：", item["answer"])
    print("--------------------------")
```

成功获取前三道题的数据。

## 6. 构建统一评测用例

### 6.1 为什么需要转换数据结构？

原始 C-Eval 数据中，题目、选项和标准答案分散在不同字段中。

为了方便后续模型推理、答案比较和评测结果统计，需要将原始数据整理成统一结构。

**目标数据结构：**

```python
{
    "case_id": 0,
    "question": "计算机网络的资源主要是指____。",
    "options": {
        "A": "选项A内容",
        "B": "选项B内容",
        "C": "选项C内容",
        "D": "选项D内容"
    },
    "expected": "C"
}
```

**字段说明：**

| 字段 | 含义 |
|---|---|
| case_id | 测试用例编号 |
| question | 题目内容 |
| options | 题目选项 |
| expected | 预期结果，即标准答案 |

### 6.2 单条数据转换

首先完成了第一道题的转换，验证了字典结构和字段提取方式。

通过：

```python
first_case["options"]["D"]
```

成功获取 D 选项的具体内容。

### 6.3 批量转换前三道题

在单条数据转换的基础上，使用列表、循环和字典完成批量转换。

**实际运行代码：**

```python
test_cases = []

for i in range(3):
    item = test_data[i]

    item_case = {
        "case_id": item["id"],
        "question": item["question"],
        "options": {
            "A": item["A"],
            "B": item["B"],
            "C": item["C"],
            "D": item["D"]
        },
        "expected": item["answer"]
    }

    test_cases.append(item_case)
```

运行成功，生成了包含三道题的评测用例列表。

**转换结果：**

| case_id | 题目 | expected |
|---|---|---|
| 0 | 计算机网络的资源主要是指____。 | C |
| 1 | ____是传输层数据交换的基本单位。 | D |
| 2 | TCP使用____次握手协议建立连接。 | C |

**验证结果：**

- 成功生成3条评测用例。
- 题目内容提取正确。
- A、B、C、D选项完整。
- 标准答案提取正确。

## 7. 初步设计评测结果字段

在完成测试用例构建后，进一步讨论了模型推理结果如何保存。

明确区分预期结果和实际结果：

| 字段 | 含义 |
|---|---|
| expected | 标准答案，即预期结果 |
| actual | 模型实际回答 |
| result | 实际结果与预期结果比较后的判断 |

**例如：**

模型回答正确：

```python
{
    "case_id": 0,
    "expected": "C",
    "actual": "C",
    "result": "PASS"
}
```

如果模型回答错误：

```python
{
    "case_id": 1,
    "expected": "D",
    "actual": "A",
    "result": "FAIL"
}
```

决定在创建评测用例时预先定义 `actual` 字段，初始值使用 `None`，待模型推理完成后再填入实际回答。

这样可以区分尚未执行推理和模型返回空内容的情况。

**初步确定的评测状态：**

| 状态 | 含义 |
|---|---|
| PASS | 模型回答正确 |
| FAIL | 模型回答错误 |
| PENDING | 尚未完成推理 |
| INVALID | 模型输出无效 |

其中，INVALID 的具体判定规则将在后续评测方案中进一步明确。

## 8. 本日学习与实践总结

本日完成了以下内容：

1. 使用 Hugging Face Datasets 加载 C-Eval 测试集。
2. 了解 Dataset 对象的字段结构及数据访问方式。
3. 掌握通过下标获取单条记录。
4. 使用 for 循环遍历指定数量的题目。
5. 理解 Dataset 切片与普通 Python 列表切片的区别。
6. 使用字典和列表将原始题目转换成统一评测用例。
7. 初步设计预期结果、实际结果和测试结论的存储结构。
8. 理解 PASS、FAIL、PENDING、INVALID 等评测状态。

## 9. 当前进度与下一步计划

### 已完成

- C-Eval 数据集加载。
- 计算机网络测试集读取。
- 前三道题数据提取。
- 前三道题标准化评测用例构建。
- 初步设计模型推理结果存储字段。

### 尚未完成

- 将前三道题扩展为完整批量评测数据。
- 接入 Qwen2.5-0.5B-Instruct 模型进行批量推理。
- 将模型实际回答写入 actual 字段。
- 实现预期答案与实际答案自动比较。
- 统计准确率及其他评测指标。

### 下一步计划

在现有评测用例结构基础上，接入 Qwen2.5-0.5B-Instruct 模型，先对前三道题进行批量推理，验证模型回答提取和结果保存流程，再逐步扩大测试样本数量。xx sx s s
