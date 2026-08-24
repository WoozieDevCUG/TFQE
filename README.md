# TFQE: 时态特征-逻辑查询嵌入

用于时态知识图谱逻辑查询问答的模糊逻辑代码实现。

## 环境要求

- Python 3.7+
- PyTorch 1.9+
- numpy
- wandb
```sh
pip install -r requirements.txt
```

## 数据准备

### 下载数据

1. 从 [Google Drive](https://drive.google.com/drive/folders/1ddkJoUBKxgonD8rYTIL_Tb3Pei_Mtvdb?usp=sharing) 或 [HuggingFace](https://huggingface.co/datasets?search=linxy) 下载 TFLEX 数据集

   可用数据集：ICEWS14、ICEWS05-15、GDELT

2. 解压得到 `data` 文件夹，放在 TFQE 目录下：

```
./TFQE-code-master/
├── data/
│   ├── ICEWS14/
│   │   ├── cache/
│   │   ├── train/
│   │   ├── test/
│   │   └── valid/
│   ├── ICEWS05-15/
│   └── GDELT/
├── main.py
├── constants.py
└── ...
```

### 转换为 TFQE 格式

使用转换脚本将 TFLEX 格式转换为 TFQE 格式：

```sh
python convert_from_pickle.py --dataset ICEWS14 --input_dir ./data --output_dir ./data
python convert_from_pickle.py --dataset ICEWS05-15 --input_dir ./data --output_dir ./data
python convert_from_pickle.py --dataset GDELT --input_dir ./data --output_dir ./data
```

转换后的数据位于：

```
./data/
├── ICEWS14-betae/
│   ├── stats.txt
│   ├── train-queries.pkl
│   ├── train-answers.pkl
│   ├── valid-queries.pkl
│   ├── valid-answers.pkl
│   ├── test-queries.pkl
│   └── test-answers.pkl
├── ICEWS05-15-betae/
└── GDELT-betae/
```

**注意**：`stats.txt` 包含实体、关系和时间戳的数量。

## 训练

### TFQE-Simple（推荐用于时态知识图谱）

TFQE-Simple 使用共享的基线性层进行关系和时间投影。

```bash
# GDELT 数据集使用 TFQE-Simple
python main.py \
    --cuda \
    --data_path data/GDELT-betae \
    --do_train --do_valid --do_test \
    --max_steps 200000 \
    --valid_steps 5000 \
    -d 800 \
    -b 512 \
    -n 128 \
    -lr 0.0005 \
    --projection_mode TFQE-Simple \
    --projection_type rtransform \
    --num_rel_base 50 \
    --gamma 0.5 \
    --logic product
```

### TFQE-Complex

TFQE-Complex 使用双路径架构并结合时态特征注意力。

```bash
# GDELT 数据集使用 TFQE-Complex
python main.py \
    --cuda \
    --data_path data/GDELT-betae \
    --do_train --do_valid --do_test \
    --max_steps 200000 \
    --valid_steps 5000 \
    -d 800 \
    -b 512 \
    -n 128 \
    -lr 0.0005 \
    --projection_mode TFQE-Complex \
    --projection_type rtransform \
    --num_rel_base 50 \
    --gamma 0.5 \
    --logic product
```

### 关键参数

| 参数 | 描述 | 默认值 |
|------|------|--------|
| `--projection_mode` | 投影模式：`TFQE-Simple`、`TFQE-Complex`、`original`、`auto` | `TFQE-Simple` |
| `--projection_type` | 投影类型：`rtransform`、`mlp`、`transe` | `rtransform` |
| `--num_rel_base` | rtransform 的基矩阵数量 | 50 |
| `-d` | 隐藏层维度 | 800 |
| `--logic` | 逻辑类型：`godel`、`luka`、`product`、`godel_gumbel` | `product` |
| `--gamma` | 边界参数 | 0.5 |
| `--loss_type` | 损失类型：`cos`、`discrete_cos`、`l2` | `cos` |
| `--regularizer` | 正则化器：`sigmoid`、`01` | `sigmoid` |

### 投影模式说明

- **TFQE-Simple**：使用共享的基线性层处理关系和时间，各自有独立的注意力权重。通过 `att × base` 基分解组合出每个关系/时间的投影矩阵。

- **TFQE-Complex**：使用两条并行路径和时态特征注意力：
  - 路径 1（Simple 路径）：e → r 投影 → t 投影
  - 路径 2：e → (r2\|t2 拼接矩阵投影) → 独立的 t3 投影
  - 时态注意力权重基于静态特征 (r1·r1) 和动态特征 (r2·t2) 组合两条路径。

- **original**：传统投影模式（无时态感知），用于静态 KG 基线。

## 静态实验

通过 `--static_mode` 开关，在保持 (e, r, t) 数据格式不变的前提下，屏蔽所有时间维度对投影和评分的贡献，实现纯静态基线实验：

```bash
python main.py \
    --cuda \
    --data_path data/GDELT-betae \
    --do_train --do_valid --do_test \
    --max_steps 200000 \
    -d 800 -b 512 -n 128 -lr 0.0005 \
    --projection_mode TFQE-Complex \
    --projection_type rtransform \
    --num_rel_base 50 \
    --gamma 0.5 --logic product \
    --static_mode
```

静态模式的行为：
- 所有时间相关参数（`time_embedding`、`time_att`、`t2_att`、`t3_att` 及无基分解版的 `time_matrix` 等）在初始化时**置零并冻结**（`requires_grad=False`）
- 前向传播中**跳过时间投影步骤**，关系投影输出直接作为最终嵌入
- 兼容所有投影模式（TFQE-Simple / TFQE-Complex）和所有消融开关

## 消融实验

通过命令行开关控制四个消融维度，可任意组合：

| 开关 | 消融点 | 行为 |
|------|--------|------|
| `--complex_avg_fusion` | Complex 不学习融合权重 | 用 0.5/0.5 固定平均替代时态注意力 softmax 融合 |
| `--complex_path2_only` | Complex 只走路径 2 | 完全绕过路径 1，输出 = 路径 2 输出 |
| `--no_base_decomp_complex` | Complex 无基分解 | 每个关系/时间直接拥有独立的矩阵参数，不再通过 `att × base` 组合 |
| `--no_base_decomp_simple` | Simple 无基分解 | Simple 侧每个关系/时间直接拥有独立矩阵 + bias |

示例——Complex 无基分解 + 平均融合：

```bash
python main.py \
    --cuda --data_path data/GDELT-betae \
    --do_train --do_valid --do_test \
    --max_steps 200000 -d 800 -b 512 -n 128 -lr 0.0005 \
    --projection_mode TFQE-Complex --projection_type rtransform \
    --num_rel_base 50 --gamma 0.5 --logic product \
    --complex_avg_fusion --no_base_decomp_complex
```

示例——Simple 无基分解：

```bash
python main.py \
    --cuda --data_path data/GDELT-betae \
    --do_train --do_valid --do_test \
    --max_steps 200000 -d 800 -b 512 -n 128 -lr 0.0005 \
    --projection_mode TFQE-Simple --projection_type rtransform \
    --num_rel_base 50 --gamma 0.5 --logic product \
    --no_base_decomp_simple
```

> **无基分解参数量提示**：开启无基分解后，关系矩阵参数量从 `n_base × d × d` 变为 `nrel × d × d`，时间矩阵从 `n_base × d × d` 变为 `ntime × d × d`，参数量会显著增大。

## 中间嵌入采样

通过 `--dump_2in_2u_dir` 开关，在评估时自动收集并保存 2in / 2u 查询结构的中间嵌入，用于分析模糊集隶属度的逐维分布：

```bash
python main.py \
    --cuda --data_path data/GDELT-betae \
    --do_test \
    --checkpoint_path ./trained_models/your_model.pt \
    --max_steps 0 \
    --projection_mode TFQE-Complex --projection_type rtransform \
    --num_rel_base 50 -d 800 \
    --dump_2in_2u_dir ./embedding_dumps
```

输出文件（每次 evaluate 生成一套，按 mode + step 命名）：

```
embedding_dumps/
├── before_neg_flat_<mode>_step<step>.npy       # 2in 否定前 q 本体，shape = (N1 × d,)
├── before_union_flat_<mode>_step<step>.npy    # 2u union 前两分支，shape = (N2 × 2 × d,)
└── dump_meta_<mode>_step<step>.pkl             # 元信息（查询数、维度等）
```

- **2in hook 位置**：进入否定运算 `negation_net(1 - q)` **之前**的 embedding（即 q 本体）
- **2u hook 位置**：进入 union 运算 `agg_net` **之前**所有分支的 embedding
- **严格逐维 flatten**：不做任何按查询求平均操作，所有查询 × 所有维度直接池化为 1D 数组

## 测试

训练好的模型将保存在 `./trained_models/` 目录下。测试命令：

```bash
python test-pretrained-model.py [DATA_NAME] [RUN_NAME]
```

## 项目结构

```
TFQE-code-master/
├── main.py                  # 主训练脚本（含静态模式、消融开关、嵌入采样参数）
├── convert_from_pickle.py    # 数据转换脚本 (TFLEX → TFQE)
├── constants.py             # 时态知识图谱的查询结构定义
├── dataloader.py            # 数据加载
├── fuzzyreasoning.py        # 模糊推理逻辑（含嵌入采样 hook）
├── operations.py            # 投影操作 (TFQE-Simple/TFQE-Complex，含静态模式与无基分解)
├── models.py                # 模型定义
├── util.py                  # 工具函数（含嵌入采样 enable/flush 逻辑）
├── regularizers.py           # 正则化器 (SigmoidRegularizer)
├── gumbel.py                # Gumbel 操作
├── run.sh                   # 示例训练脚本
└── README.md
```