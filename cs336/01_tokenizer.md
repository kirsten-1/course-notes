# 01 · Tokenizer 分词器与 Byte-level BPE 从零实现

Tokenizer 是大语言模型与原始文本之间的唯一接口，它把变长 Unicode 字符串映射到离散整数序列 $x = (x_1, \dots, x_T) \in \{0, \dots, V-1\}^T$。这个模块的工程细节直接决定模型能不能处理任意语言与符号、训练/推理序列有多长、Embedding/LM-head 占多少显存，以及并行预处理时会不会悄悄引入边界错误。

---

## 模块导览（Basic → Deep）

| 层级 | 小节 | 核心问题 | 对应作业 / 参考 |
| :--- | :--- | :--- | :--- |
| Basic | [1. 四类分词粒度与失败模式](#1-四类分词粒度与失败模式) | 为什么现代 LLM 几乎都选字节级子词而不是字符/词/纯字节？ | CS336 Lecture 1 |
| Basic | [2. Unicode 与 UTF-8 位打包机制](#2-unicode-与-utf-8-位打包机制) | `'a'`、`'中'`、`'🔥'` 如何变成 1–4 个无 OOV 字节？ | RFC 3629 / CS336 A1 |
| Basic | [3. 正则预分词与特殊 Token 隔离](#3-正则预分词与特殊-token-隔离) | 为什么要先按 GPT-2 正则切块再做 BPE？ | `tiktoken` / GPT-2 |
| Basic | [4. BPE 训练算法与 6 步手算全流程](#4-bpe-训练算法与-6-步手算全流程) | 并列最高频怎么决胜？每步状态如何更新？ | CS336 A1 §2.4 |
| Basic | [5. BPE 编码（encode）与解码（decode）](#5-bpe-编码encode与解码decode) | 为什么编码必须按训练 `rank` 而非输入局部频次合并？ | CS336 A1 §2.6 |
| Deep | [6. 性能瓶颈、重叠计数陷阱与完整实现](#6-性能瓶颈重叠计数陷阱与完整实现) | 怎么把 $O(K\cdot N)$ 加速到可训练 GB 级语料？ | `karpathy/minbpe` / A1 §2.5 |
| Deep | [7. 词表大小权衡与显存/磁盘账](#7-词表大小权衡与显存磁盘账) | 词表从 32k 扩到 128k 多花多少显存？数据集存 `uint16` 还是 `uint32`？ | LLaMA-3 / GPT-2 |
| Deep | [8. 相邻算法对比：BPE / WordPiece / Unigram](#8-相邻算法对比bpe--wordpiece--unigram) | BERT、LLaMA、Gemma/T5 各自的选型差异 | Sennrich 2016 / Kudo 2018 |
| Deep | [9. 常见 Silent Bug 诊断表](#9-常见-silent-bug-诊断表) | 不报错但静默算错的 6 个高频坑 | CS336 A1 常见失分点 |

![Byte-level BPE 流水线与压缩率演化](./assets/01_bpe_pipeline.png)

---

## 1. 四类分词粒度与失败模式

如果没有合理的子词切分，语言模型会在词表大小 $V$ 与序列长度 $T$ 之间卡死：

- **Word-level（按词切分）**：遇上新词、拼写变体、代码标识符（如 `get_user_by_id_v2`）直接变成 `<unk>`（OOV，Out-of-Vocabulary）；中文、日文无空格，还得额外依赖分词器。
- **Character-level（按 Unicode 字符切分）**：虽然词表缩小，但 Unicode 码位超过 15 万（实际常用也数以万计），生僻字和 emoji 仍会 OOV；且英语单词平均 ~5 字符，序列长度膨胀 ~4–5 倍，自注意力开销 $O(T^2)$ 暴涨 16–25 倍。
- **Pure Byte-level（按 UTF-8 单字节切分）**：词表固定为 256，彻底零 OOV；但英语序列膨胀 ~4 倍、中文每个汉字 3 字节、emoji 4 字节，模型要把大量算力和上下文窗口浪费在“拼出字符和常见词”上。
- **Byte-level Subword（字节级子词，如 Byte-level BPE）**：以 256 个字节作为底层字母表，把高频字节组合迭代合并成新 token。既保证任意字节流可无损表示（零 OOV），又能把常见词干、中文常用词、代码缩进压成单个 token。

| 粒度 | 典型词表 $V$ | OOV 风险 | 典型英语压缩率 (bytes/token) | 序列长度对 $O(T^2)$ 的影响 | 代表 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Word-level | 100k–1M+ | 高（生僻词/代码变 `<unk>`） | ~5–6 | 最短，但 Embedding/LM-head 爆炸 | 早期 Word2Vec / n-gram LM |
| Character-level | 数百–数万 | 中（冷门 Unicode/emoji） | ~1.0 | 极长（相对子词约 4×，注意力 16×） | Char-RNN |
| Pure Byte-level | 256 | 零（任意合法/非法字节） | 1.0 | 最长（相对子词约 4×–5×，注意力 16×–25×） | ByT5 |
| **Byte-level BPE** | **32k–152k** | **零** | **~3.5–4.5**（英文） | 均衡（可按算力与多语言需求调节 $V$） | GPT-2/4、LLaMA-3、Qwen |

---

## 2. Unicode 与 UTF-8 位打包机制

### 2.1 Unicode 码位 vs 字节编码

- **Unicode 码位（code point）**：给每个抽象字符分配的整数编号，范围 `U+0000` 到 `U+10FFFF`（Python `ord(ch)`）。注意码位不是存储格式。
- **UTF-8 / UTF-16 / UTF-32**：把码位编码成具体字节序列（bytes）的规则。

| 编码 | 单字符字节数 | 典型英文占用 | 典型汉字占用 | 前缀特征 | Byte-level BPE 采用情况 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **UTF-8** | 1 / 2 / 3 / 4（变长） | 1 B | 3 B | 兼容 ASCII；首字节高位 `1` 的个数指示总字节数，续字节恒为 `10xxxxxx` | **主流标准**（英语紧凑、完全兼容 ASCII） |
| UTF-16 | 2 / 4（变长） | 2 B | 2 B | 需处理字节序（BOM / endian） | 极少（英文空间翻倍，出现大量 `0x00`） |
| UTF-32 | 4（定长） | 4 B | 4 B | 无前缀，浪费极大 | 不用（英文浪费 4×） |

### 2.2 UTF-8 位打包规则

| 码位范围 | 字节数 | 二进制模板（`x` 填入码位有效二进制位，高位补 `0`） |
| :--- | :--- | :--- |
| `U+0000` – `U+007F` | 1 | `0xxxxxxx` |
| `U+0080` – `U+07FF` | 2 | `110xxxxx 10xxxxxx` |
| `U+0800` – `U+FFFF` | 3 | `1110xxxx 10xxxxxx 10xxxxxx` |
| `U+10000` – `U+10FFFF` | 4 | `11110xxx 10xxxxxx 10xxxxxx 10xxxxxx` |

### 2.3 小算例：手算 `'a'`、`'中'`、`'🔥'` 的 UTF-8 字节

1. **`'a'`（`U+0061`，7 位二进制 `1100001`）**
   - 落在 1 字节范围 → 模板 `0xxxxxxx`
   - 填位：`0` + `1100001` = `01100001` = **`0x61`** = 十进制 **`[97]`**（1 字节）。
2. **`'中'`（`U+4E2D`，二进制 `100 1110 0010 1101`，共 15 位，补前导 0 成 16 位 `0100 1110 0010 1101`）**
   - 落在 3 字节范围 → 模板 `1110xxxx 10xxxxxx 10xxxxxx`（共 4+6+6 = 16 个 `x`）
   - 切分组：`0100` | `111000` | `101101`
   - 填位：`11100100` `10111000` `10101101` = **`0xE4 0xB8 0xAD`** = 十进制 **`[228, 184, 173]`**（3 字节）。
3. **`'🔥'`（`U+1F525`，二进制 `1 1111 0101 0010 0101`，17 位，补前导 0 成 21 位 `00001 111101 010010 100101`）**
   - 落在 4 字节范围 → 模板 `11110xxx 10xxxxxx 10xxxxxx 10xxxxxx`（共 3+6+6+6 = 21 个 `x`）
   - 切分组：`000` | `011111` | `010100` | `100101`
   - 填位：`11110000` `10011111` `10010100` `10100101` = **`0xF0 0x9F 0x94 0xA5`** = 十进制 **`[240, 159, 148, 165]`**（4 字节）。

> 关键推论：因为 UTF-8 续字节永远落在 `0x80..0xBF`（即十进制 `128..191`），ASCII 单字节永远落在 `0x00..0x7F`（`0..127`），**任何合法汉字的字节内部绝不会意外撞上英文字符或标点字节**。但如果在训练或截断时把多字节字符从中间切开，单个 token 对应的字节片段可能不是合法 UTF-8，因此解码时必须先拼接所有 token 的 bytes 再统一 decode（见第 5.3 节）。

---

## 3. 正则预分词与特殊 Token 隔离

### 3.1 为什么不能直接对整篇文档跑 BPE？

假设语料里有 `"dog."`、`"dog!"`、`"dog?"` 和 `"dog "`。如果直接跨边界跑 BPE，高频标点或空格会与词尾合并，导致词表里同时出现 `dog.`、`dog!`、`dog?`、`dog,` 四个重复 token，白白挤占词表容量且泛化变差。

**解决方式**：在 BPE 统计前先做一次 **Regex Pre-tokenization（正则预分词）**，把原始文本切成互不跨越的块（pre-tokens），BPE 的统计与合并**严格只在块内进行**。

### 3.2 GPT-2 正则逐分支拆解

CS336 Assignment 1 采用 GPT-2 / `tiktoken` 的经典模式（注意必须用第三方库 **`regex`**，标准库 `re` 不支持 `\p{L}`、`\p{N}` Unicode 属性类）：

```python
import regex as re

GPT2_PAT = re.compile(
    r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
)
```

| 分支 | 匹配对象 | 设计目的 |
| :--- | :--- | :--- |
| `'(?:[sdmt]\|ll\|ve\|re)` | 英文缩写后缀（`'s`、`'d`、`'m`、`'t`、`'ll`、`'ve`、`'re`） | 将缩写独立切出；注意 GPT-2 原版区分大小写（`'S` 不会命中） |
| ` ?\p{L}+` | 可选**前导**单个空格 + 连续 Unicode 字母 | 英文高频词把前面空格一起吸进 token（如 `" the"`），节省单独的空格 token |
| ` ?\p{N}+` | 可选前导空格 + 连续数字 | 数字不与字母/标点粘连；后续如 LLaMA-3 改用 `\p{N}{1,3}` 避免长数字乱合并 |
| ` ?[^\s\p{L}\p{N}]+` | 可选前导空格 + 连续标点/符号 | 标点与单词彻底隔离（防止 `"dog."` 吞掉标点） |
| `\s+(?!\S)` | 尾部**紧跟空白或结尾**的连续空白 | 例如 `"foo   bar"` 中前两个空格 `"  "` 独立成块，最后一个空格留给下一分支匹配 `" bar"` |
| `\s+` | 其余空白（如换行 `\n\n`、文末空白） | 兜底捕获剩余连续空白 |

> **小例子**：输入 `"don't  stop!"` 被切分为：`['don', "'t", ' ', ' stop', '!']`（其中 `'don'` 无前导空格、`"'t"` 独立、`' '` 被 `\s+(?!\S)` 拆出、`' stop'` 吸进前一个空格、`'!'` 独立）。
> 思考：`dog.` 中 `'dog'` 和 `'.'` 被拆成两个 pre-token，合并阶段永远不会生成 `dog.`。

### 3.3 特殊 Token（Special Tokens）的隔离与前缀坑

特殊 token（如 `<|endoftext|>`、`<|im_start|>`、`<|im_end|>`）用于标记文档边界或对话角色，**必须在正则预分词之前先切分剥离**，否则 `<|endoftext|>` 会被标点/字母分支拆碎成 `<|`、`endoftext`、`|>`，并错误地参与 BPE 合并。

- **训练时**：用 `re.split("|".join(re.escape(st) for st in special_tokens), text)` 把文档切开，只在**普通文本片段**上跑 `GPT2_PAT.finditer` 和词频统计；特殊 token 直接写入词表，不参与 merge。
- **编码时**：用**带捕获组**的正则 `re.split(f"({pattern})", text)` 保留特殊 token 本身；遇到特殊 token 直接查表输出其 ID。
- **重叠前缀陷阱**：如果 `special_tokens = ["<|eot|>", "<|eot|><|eot|>"]`，不排序直接拼 `|` 正则会先命中短的 `<|eot|>`！**必须按长度降序排列**：
  ```python
  sorted_special = sorted(special_tokens, key=len, reverse=True)
  pattern = "|".join(re.escape(s) for s in sorted_special)
  ```

---

## 4. BPE 训练算法与 6 步手算全流程

### 4.1 形式化定义与符号表

给定预处理后的预分词多重集合 $\mathcal{W} = \{(w_j, c_j)\}_{j=1}^{M}$、目标词表大小 $V$ 与特殊 token 集合 $\mathcal{S}$：

- **初始状态（Initial State）**：
  - `vocab` 填入单字节 `0..255`（共 256 项）与特殊 token（共 $|\mathcal{S}|$ 项），此时 $|V_0| = 256 + |\mathcal{S}|$。
  - `merges` 为空列表 `[]`。
  - 每个预分词 $w_j$ 表示为单字节元组序列，例如 `"low"` $\to$ `(b'l', b'o', b'w')`。
- **目标状态（Target State）**：迭代执行 $K = V - (256 + |\mathcal{S}|)$ 次合并，得到完整有序合并表 `merges` $= [p^{(1)}, \dots, p^{(K)}]$ 和最终词表 `vocab`（大小为 $V$）。

第 $t$ 步的 pair 统计与合并选择公式：

$$
\text{count}_t(a, b) = \sum_{(w, c) \in \mathcal{W}^{(t-1)}} c \cdot \sum_{i=1}^{|w|-1} \mathbb{I}\big[w_i = a \land w_{i+1} = b\big]
$$

$$
p^{(t)} = (a^*, b^*) = \arg\max_{(a, b)} \Big(\text{count}_t(a, b),\; (a, b)\Big)
$$

| 符号 | 含义 | 类型 / 约束 |
| :--- | :--- | :--- |
| $w = (w_1, \dots, w_L)$ | 某个唯一预分词当前的 token 序列 | `tuple[bytes, ...]` |
| $c$ | 该预分词在语料中的出现频次 | 正整数（相同 pre-token 去重求和后加速统计） |
| $\text{count}_t(a, b)$ | 第 $t$ 步所有预分词中相邻 pair $(a, b)$ 的加权总频次 | 非负整数 |
| $\arg\max(\text{count}, (a, b))$ | 主键取最高频次；**频次并列时按 bytes 元组字典序取最大** | 确定性决胜规则（CS336 A1 规范） |
| $a^* \Vert b^*$ | 字节拼接生成的新 token（PyTorch/Python 中即 `a + b`） | `bytes`，分配 ID $= |V_0| + t - 1$ |

### 4.2 每步状态边界（测量 vs 原地修改 vs 下一步输入）

| 阶段 | 具体对象 | 说明 |
| :--- | :--- | :--- |
| **本步测量（只读快照）** | `pair_counts` | 基于 $\mathcal{W}^{(t-1)}$ 计算各相邻 pair 加权频次，选出 $p^{(t)} = (a^*, b^*)$ |
| **原地写入（持久化产出）** | `merges.append(p^{(t)})`、`vocab[next_id] = a^* + b^*` | `merges` 的**下标顺序**就是未来 `encode()` 的优先级 `rank` |
| **传入下一步的状态** | $\mathcal{W}^{(t)}$ | 将 $\mathcal{W}^{(t-1)}$ 中所有包含 $(a^*, b^*)$ 的预分词从左到右非重叠替换成新 token $a^* \Vert b^*$，作为第 $t+1$ 步输入 |

### 4.3 精确算例：6 步手算全流程（CS336 经典小语料）

设预处理后语料（不计空格）包含 4 个唯一预分词：

$$\mathcal{W}^{(0)} = \{\text{"low"}: 5,\; \text{"lower"}: 2,\; \text{"widest"}: 3,\; \text{"newest"}: 6\}$$

初始总字节数（即初始总 token 数）：
$$5\times 3 + 2\times 5 + 3\times 6 + 6\times 6 = 15 + 10 + 18 + 36 = \mathbf{79}$$

以下每一步的最高频 pair、决胜过程与压缩率（$\text{bytes/token} = 79 / T^{(t)}$）均经程序核验：

| 步数 $t$ | 频次前列的候选 pair | 并列最高频？字典序决胜 | 选定合并 → 新 token | 减少 token 数 | 新总 token $T^{(t)}$ | 压缩率 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **0** | 初始单字节状态 | — | — | — | **79** | **1.00×** |
| **1** | `(e,s):9`, `(s,t):9`, `(w,e):8`, `(l,o):7`, `(o,w):7`, `(n,e):6` | 并列 9：`[(e,s), (s,t)]` → `b's' > b'e'` | `(b's', b't')` → **`b'st'`** | $-9$ | **70** | **1.13×** |
| **2** | `(e,st):9`, `(w,e):8`, `(l,o):7`, `(o,w):7`, `(n,e):6`, `(e,w):6` | 唯一最高 9 | `(b'e', b'st')` → **`b'est'`** | $-9$ | **61** | **1.30×** |
| **3** | `(l,o):7`, `(o,w):7`, `(n,e):6`, `(e,w):6`, `(w,est):6`, `(w,i):3` | 并列 7：`[(l,o), (o,w)]` → `b'o' > b'l'` | `(b'o', b'w')` → **`b'ow'`** | $-7$ | **54** | **1.46×** |
| **4** | `(l,ow):7`, `(n,e):6`, `(e,w):6`, `(w,est):6`, `(w,i):3`, `(i,d):3` | 唯一最高 7 | `(b'l', b'ow')` → **`b'low'`** | $-7$ | **47** | **1.68×** |
| **5** | `(n,e):6`, `(e,w):6`, `(w,est):6`, `(w,i):3`, `(i,d):3`, `(d,est):3` | 并列 6：`[(e,w), (n,e), (w,est)]` → `b'w' > b'n' > b'e'` | `(b'w', b'est')` → **`b'west'`** | $-6$ | **41** | **1.93×** |
| **6** | `(n,e):6`, `(e,west):6`, `(w,i):3`, `(i,d):3`, `(d,est):3`, `(low,e):2` | 并列 6：`[(e,west), (n,e)]` → `b'n' > b'e'` | `(b'n', b'e')` → **`b'ne'`** | $-6$ | **35** | **2.26×** |

6 步后预分词表 $\mathcal{W}^{(6)}$ 变为：
- `5× (b'low',)`
- `2× (b'low', b'e', b'r')`
- `3× (b'w', b'i', b'd', b'est')`
- `6× (b'ne', b'west')`

验证总 token 数：$5\times 1 + 2\times 3 + 3\times 4 + 6\times 2 = 5 + 6 + 12 + 12 = 35$。压缩率：$79 / 35 \approx 2.257\times$，序列缩短 $(79 - 35)/79 \approx 55.7\%$。

> **关于 Python 元组字典序的一个常见误区**：Python 比较 `(b'lo', b'w')` 和 `(b'l', b'ow')` 时先比较**第 0 个元素**，`b'lo' > b'l'` 为 `True`，因此 `(b'lo', b'w') > (b'l', b'ow')`；不是把两个 bytes 拼起来再比（拼接后两者都是 `b'low'`）。若直接用 `pair` 的整数 ID 元组 `(id_a, id_b)` 比较，顺序还会和 bytes 字典序完全不同——必须使用 `bytes` 元组做 tie-break。

---

## 5. BPE 编码（`encode`）与解码（`decode`）

### 5.1 编码必须按训练 `rank` 顺序合并

拿到上节训练好的有序列表 `merges`，定义 `ranks[pair] = idx`（下标越小优先级越高，最早学到的 merge 最先应用）。编码单个 pre-token 时：

1. 先将其转为单字节列表 `[bytes([b]) for b in pretoken.encode("utf-8")]`。
2. 不断寻找当前序列所有相邻 pair 中 **`ranks.get(pair, +∞)` 最小**的那个 pair。
3. 若所有相邻 pair 都不在 `ranks` 中，停止；否则把该 pair 从左到右非重叠合并，回到第 2 步。
4. 最后查 `token_to_id[tok]` 输出整数 ID 列表。

**算例：用 4.3 节学到的 6 条 merges 编码新词 `"lowest"`**：
- `ranks = {(s,t):0, (e,st):1, (o,w):2, (l,ow):3, (w,est):4, (n,e):5}`
- 初始：`(b'l', b'o', b'w', b'e', b's', b't')`
- 当前可命中 pair：`{(o,w):2, (s,t):0}` → 最小 rank 为 `0` → 合并 `(s,t)` → `(b'l', b'o', b'w', b'e', b'st')`
- 当前可命中 pair：`{(o,w):2, (e,st):1}` → 最小 rank 为 `1` → 合并 `(e,st)` → `(b'l', b'o', b'w', b'est')`
- 当前可命中 pair：`{(o,w):2, (w,est):4}` → 最小 rank 为 `2` → 合并 `(o,w)` → `(b'l', b'ow', b'est')`
- 当前可命中 pair：`{(l,ow):3}` → 最小 rank 为 `3` → 合并 `(l,ow)` → **`(b'low', b'est')`**（结束！）

### 5.2 反例：为什么严禁按输入文本的局部频次合并？

假设训练所得 `merges = [(b'a', b'b'), (b'b', b'a')]`（即 `rank (a,b) = 0`，`rank (b,a) = 1`）。输入测试串 `"babab"`：
- **正确（按训练 `rank`）**：`{(b,a):1, (a,b):0}` → 选 rank `0` 的 `(a,b)` → **`[b'b', b'ab', b'ab']`**。
- **错误（按输入局部频次 + 字典序决胜）**：`(b,a)` 出现 2 次，`(a,b)` 出现 2 次 → 字典序选 `(b,a)` → **`[b'ba', b'ba', b'b']`**。

这会导致同一字符串被切出训练分布里从未出现过的 token 组合，严重破坏模型输入分布。

### 5.3 流式编码（`encode_iterable`）与安全解码（`decode`）

- **流式编码**：预训练语料动辄数十 GB 到 TB，不能把整个文件读进内存再 `encode()`。实现 `encode_iterable(iterable: Iterable[str]) -> Iterator[int]` 逐行/逐块 `yield` token ID，可以把内存占用压到常数级。
- **安全解码**：
  ```python
  def decode(self, ids: list[int]) -> str:
      raw_bytes = b"".join(self.vocab[i] for i in ids)
      return raw_bytes.decode("utf-8", errors="replace")
  ```
  两个要点：(1) **先拼接再 `.decode()`**，不要逐个 token `.decode()`，否则跨 token 的多字节汉字会被截成非法字节；(2) 用 `errors="replace"`（非法序列替换为 `U+FFFD` 替代字符），防止模型采样出非法字节组合时解码抛出 `UnicodeDecodeError`。

---

## 6. 性能瓶颈、重叠计数陷阱与完整实现

### 6.1 朴素训练 vs 增量优化

设语料经去重后有 $M$ 个唯一预分词、平均长度 $L$，总合併步数为 $K$（例如 GPT-2 为 $K = 50{,}000$）：

- **朴素实现**：每一步都把全部 $M$ 个预分词从头扫一遍重新统计 `pair_counts`，复杂度约为 $O(K \cdot M \cdot L)$。当 OpenWebText 级别 $M \approx 10^6$、$K \approx 32{,}000$ 时会慢到不可接受。
- **工程优化三板斧**：
  1. **预处理并行化**：先扫描文件找到 `<|endoftext|>` 对齐的字节偏移（chunk boundary），用 `multiprocessing` 并行做 `GPT2_PAT` 切分与本地 `Counter` 统计，最后合并字典。**切分点不对齐 `<|endoftext|>` 会把词腰斩**，产生假 pre-token。
  2. **增量更新 `pair_counts` + 倒排索引**：维护 `pair_to_words: dict[tuple[bytes, bytes], set[int]]`。合并 $(a, b)$ 时，只遍历包含 $(a, b)$ 的那些词，局部扣减受影响的旧 pair 计数、加上生成的新 pair 计数，复杂度从 $O(M\cdot L)$ 降到只与受影响词数成正比。
  3. **惰性最大堆（Lazy Max-Heap）或分桶维护最大值**：每次找最大值时不用 $O(|\text{pairs}|)$ 全表 `max()`；Python `heapq` 只支持最小堆，注意需要自定义封装器把字节元组取反比较（**高频优先、字典序大优先**）。

### 6.2 增量更新时的重叠 Pair 计数陷阱（高频 Bug）

如果一个预分词是 `"aaa"`（频次 $c=1$），合并 `(b'a', b'a')` → `b'aa'`：
- 合并前序列：`[a, a, a]` → **相邻 pair 为 `{(a,a): 2}`**（位置 0–1 和 1–2）。
- 从左到右非重叠合并后：`[aa, a]` → **相邻 pair 为 `{(aa,a): 1}`**。
- **错误写法**：合并时只对新出现的邻接 pair `(aa, a)` 加 1、对 `(a, a)` 减 1（以为合并了 1 次）。这会残留幽灵计数 `(a, a): 1`，污染后续所有步！
- **稳妥写法**：在局部词更新函数中，先把该词**修改前**的所有相邻 pair 从 `pair_counts` 中扣除 `c`，完成左到右合并得到 `new_tokens`，再把 `new_tokens` 的所有相邻 pair 加回 `c`（并同步更新 `pair_to_words`）。虽然多几行哈希操作，但对 `"aaa"`、`"aaaa"`、`"abab"` 等任意重叠情况 **100% 精确无漏洞**。

### 6.3 可直接运行的精简 Byte-level BPE 实现

```python
from __future__ import annotations
from collections import Counter, defaultdict
from typing import Iterable, Iterator
import regex as re

GPT2_PAT = re.compile(
    r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
)


def merge_seq(tokens: tuple[bytes, ...], pair: tuple[bytes, bytes]) -> tuple[bytes, ...]:
    a, b = pair
    merged = a + b
    out: list[bytes] = []
    i = 0
    n = len(tokens)
    while i < n:
        if i + 1 < n and tokens[i] == a and tokens[i + 1] == b:
            out.append(merged)
            i += 2
        else:
            out.append(tokens[i])
            i += 1
    return tuple(out)


def train_bpe(
    text: str,
    vocab_size: int,
    special_tokens: list[str] | None = None,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    special_tokens = special_tokens or []
    base_vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    next_id = 256
    for st in special_tokens:
        base_vocab[next_id] = st.encode("utf-8")
        next_id += 1

    num_merges = vocab_size - len(base_vocab)
    if num_merges < 0:
        raise ValueError(f"vocab_size={vocab_size} < base={len(base_vocab)}")

    # 1. 先隔离 special tokens，再做正则预分词并聚合词频
    if special_tokens:
        st_pat = "|".join(re.escape(s) for s in sorted(special_tokens, key=len, reverse=True))
        chunks = re.split(st_pat, text)
    else:
        chunks = [text]

    word_counter: Counter[bytes] = Counter()
    for chunk in chunks:
        for m in GPT2_PAT.finditer(chunk):
            word_counter[m.group(0).encode("utf-8")] += 1

    words: list[tuple[bytes, ...]] = [tuple(bytes([b]) for b in w) for w in word_counter]
    freqs: list[int] = list(word_counter.values())

    # 2. 初始化 pair_counts 与倒排索引 pair_to_words
    pair_counts: Counter[tuple[bytes, bytes]] = Counter()
    pair_to_words: dict[tuple[bytes, bytes], set[int]] = defaultdict(set)
    for wid, (toks, c) in enumerate(zip(words, freqs)):
        for i in range(len(toks) - 1):
            p = (toks[i], toks[i + 1])
            pair_counts[p] += c
            pair_to_words[p].add(wid)

    # 3. 迭代合并（注：超大语料可将下方 max() 替换为惰性最大堆）
    merges: list[tuple[bytes, bytes]] = []
    for _ in range(num_merges):
        if not pair_counts:
            break
        best_pair = max(pair_counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
        if pair_counts[best_pair] <= 0:
            break
        merges.append(best_pair)
        base_vocab[next_id] = best_pair[0] + best_pair[1]
        next_id += 1

        affected = list(pair_to_words.get(best_pair, ()))
        for wid in affected:
            old_toks = words[wid]
            new_toks = merge_seq(old_toks, best_pair)
            if new_toks == old_toks:
                continue
            c = freqs[wid]
            # 先完整扣减旧词 pair，再加回新词 pair，规避 aaa / abab 重叠计数错误
            for i in range(len(old_toks) - 1):
                p = (old_toks[i], old_toks[i + 1])
                pair_counts[p] -= c
                if pair_counts[p] == 0:
                    del pair_counts[p]
            for i in range(len(new_toks) - 1):
                p = (new_toks[i], new_toks[i + 1])
                pair_counts[p] += c
                pair_to_words[p].add(wid)
            words[wid] = new_toks

        pair_to_words.pop(best_pair, None)

    return base_vocab, merges


class BPETokenizer:
    def __init__(
        self,
        vocab: dict[int, bytes],
        merges: list[tuple[bytes, bytes]],
        special_tokens: list[str] | None = None,
    ):
        self.vocab = dict(vocab)
        self.merges = list(merges)
        self.ranks = {pair: i for i, pair in enumerate(self.merges)}
        self.bytes_to_id = {b: i for i, b in self.vocab.items()}
        self.special_tokens = sorted(special_tokens or [], key=len, reverse=True)
        self._st_set = set(self.special_tokens)
        self._st_re = (
            re.compile("(" + "|".join(re.escape(s) for s in self.special_tokens) + ")")
            if self.special_tokens
            else None
        )

    def _encode_pretoken(self, chunk: str) -> list[int]:
        toks = tuple(bytes([b]) for b in chunk.encode("utf-8"))
        while len(toks) >= 2:
            pairs = {(toks[i], toks[i + 1]) for i in range(len(toks) - 1)}
            best = min(pairs, key=lambda p: self.ranks.get(p, float("inf")))
            if best not in self.ranks:
                break
            toks = merge_seq(toks, best)
        return [self.bytes_to_id[t] for t in toks]

    def encode(self, text: str) -> list[int]:
        parts = self._st_re.split(text) if self._st_re else [text]
        ids: list[int] = []
        for part in parts:
            if not part:
                continue
            if part in self._st_set:
                ids.append(self.bytes_to_id[part.encode("utf-8")])
            else:
                for m in GPT2_PAT.finditer(part):
                    ids.extend(self._encode_pretoken(m.group(0)))
        return ids

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        for line in iterable:
            yield from self.encode(line)

    def decode(self, ids: list[int]) -> str:
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")
```

> 注：生产级推理/预处理请优先使用 Rust 实现的 `tiktoken` 或 Hugging Face `tokenizers`（速度较纯 Python 快 2–3 个数量级）；上述代码保留了完整的语义细节与边界控制，用于对齐 CS336 实现规范。

---

## 7. 词表大小权衡与显存/磁盘账

扩大词表 $V$ 会带来双向权衡：

- **收益**：提高压缩率（bytes/token），缩短序列长度 $T$，间接降低注意力 $O(T^2)$ 计算量和 KV Cache 占用，并显著改善多语言与代码效率。
- **代价**：(1) 增大 Embedding 与 LM-head 参数量及 softmax 计算量；(2) 低频 token 出现次数稀疏，导致其向量训练不充分；(3) 当 $V > 65{,}535$ 时，数据集 ID 必须从 `uint16` 升到 `uint32`，存储体积翻倍。

### 7.1 精确显存与存储算例

1. **Embedding 参数显存（以隐藏维 $d = 4{,}096$、`bf16` 每参数 2 B 计，不计 LM-head 是否绑定权重）**
   - $V = 32{,}000$（如早期 LLaMA-1/2）：
     $$32{,}000 \times 4{,}096 \times 2\text{ B} = 262{,}144{,}000\text{ B} = \mathbf{250.0\text{ MiB}}$$
   - $V = 128{,}256$（如 LLaMA-3）：
     $$128{,}256 \times 4{,}096 \times 2\text{ B} = 1{,}050{,}673{,}152\text{ B} = \mathbf{1{,}002.0\text{ MiB}}$$
   - 若 Embedding 与 LM-head **不共享权重（untied）**，仅词表层就增加 $2 \times (1{,}002.0 - 250.0) = \mathbf{1{,}504.0\text{ MiB}}$ 参数显存（在 AdamW `fp32` 优化器状态下还要叠加权重副本与一二阶矩，放大至约 6–8×）。

2. **预处理后数据集磁盘体积（`uint16` vs `uint32`）**
   - `uint16` 最大表示 $2^{16} - 1 = 65{,}535$，覆盖 GPT-2（$V = 50{,}257$）。$10^{10}$（10 B）token 占用：
     $$10^{10} \times 2\text{ B} = 20.0\text{ GB}\;(18.6\text{ GiB})$$
   - LLaMA-3（$V = 128{,}256 > 65{,}535$）必须用 `uint32`（每 token 4 B）。$1.5 \times 10^{13}$（15 T）token 占用：
     $$1.5 \times 10^{13} \times 4\text{ B} = 60{,}000\text{ GB} = \mathbf{60.0\text{ TB}}\;(55.9\text{ TiB})$$

3. **压缩率对训练计算量的间接影响**
   - 同样 1,000 字节文本，若英语压缩率从 $2.5$ 提到 $4.0\text{ bytes/token}$，序列长度 $T$ 从 $400$ 降到 $250$：
     - 线性层 FLOPs 降为 $250 / 400 = \mathbf{62.5\%}$；
     - 自注意力分数矩阵 $T^2$ 降为 $(250 / 400)^2 = \mathbf{39.1\%}$。

---

## 8. 相邻算法对比：BPE / WordPiece / Unigram

| 维度 | Byte-level BPE | WordPiece | Unigram LM（SentencePiece） |
| :--- | :--- | :--- | :--- |
| **构建方向** | 自底向上（256 字节起步，逐步**合并**） | 自底向上（逐步**合并**） | 自顶向下（大候选词表起步，逐步**裁剪**） |
| **选择准则** | 相邻 pair 频次最高 $\text{count}(a, b)$ | 互信息风格得分 $\frac{\text{count}(ab)}{\text{count}(a)\cdot\text{count}(b)}$ | 移除该 token 后语料对数似然下降最小 |
| **编码推理** | 按训练 `rank` 确定性贪心合并 | 最长前缀匹配 | Viterbi 动态规划求最大概率切分（支持 Subword Regularization 采样） |
| **代表模型** | GPT-2/4、LLaMA-3、Qwen、DeepSeek | BERT、DistilBERT | T5、mT5、ALBERT、Gemma（早期/部分） |
| **工程特点** | 零 OOV、实现简单、推理极快 | 英文效果好，常见形态含 `##` 前缀 | 概率建模更严谨，多语言切分自然；需依赖 byte fallback 保零 OOV |

---

## 9. 常见 Silent Bug 诊断表

| 现象 | 根因 | 修复方式 |
| :--- | :--- | :--- |
| `re.error: bad escape \p` | 用了标准库 `re` 而非 `regex` | `import regex as re` |
| 训练耗时高且多出带 `<\|` 的奇怪 token | 没在预分词前隔离 special tokens | 先按降序长度的 `re.escape` 正则切开，普通片段才跑 `GPT2_PAT` |
| 测试用例对 `"aaa"` 后续合并顺序对不上 | 增量扣减只减了合并次数而不是重建该词旧/新 pair 差集 | 在受影响词内全量减旧 pair、全量加新 pair |
| 某些 tie-break 样例与参考输出不同 | 按 `(id_a, id_b)` 或拼接串 `a+b` 决胜 | 严格用 `(freq, (bytes_a, bytes_b))` 作为 `max` key |
| `encode()` 对特定词切分与参考答案不一致 | 按测试串局部频次合并，而不是按 `merges` 下标 `rank` | `min(pairs, key=lambda p: ranks.get(p, inf))` |
| 中文/emoji 解码抛出 `UnicodeDecodeError` | 逐 token 调用 `.decode("utf-8")` | 先 `b"".join(...)` 再 `.decode("utf-8", errors="replace")` |
| 多进程预处理后词频与单进程略有出入 | 文件分块偏移切在单词或 `<\|endoftext\|>` 中间 | 分块边界向后搜索下一个 `<\|endoftext\|>` 对齐 |

---

## 10. 自检清单

1. 不查表手写 `'中'`（`U+4E2D`）与 `'🔥'`（`U+1F525`）的 UTF-8 字节序列，解释为什么合法 UTF-8 不会发生 ASCII 字节冲突。
2. 解释 `GPT2_PAT` 中 ` ?\p{L}+` 和 `\s+(?!\S)` 各自的作用，以及输入 `"don't  stop!"` 的预分词结果。
3. 给定 `{low:5, lower:2, widest:3, newest:6}`，独立复算前 6 步 merge，确认每一步并列最高频时的字典序决胜对象。
4. 用 `"babab"` + `merges=[(a,b), (b,a)]` 说明 `encode()` 为什么必须按训练 `rank` 而非局部频次合并。
5. 解释增量更新中 `"aaa"` 的幽灵计数问题，以及并行预处理为什么要对齐 `<|endoftext|>`。
6. 计算当 $V = 128{,}256$、$d = 4{,}096$、`bf16` 且 untied LM-head 时词表层的总参数显存，并说明 15T token 必须用 `uint32` 带来的存储增量。

---

## 权威参考

- [Stanford CS336 Assignment 1: Basics（`stanford-cs336/assignment1-basics`）](https://github.com/stanford-cs336/assignment1-basics)
- [karpathy/minbpe（最小可读 Byte-level BPE 教学实现）](https://github.com/karpathy/minbpe)
- [openai/tiktoken（生产级 Rust BPE 与 GPT-2/cl100k 正则）](https://github.com/openai/tiktoken)
- [Sennrich et al. (2016) — Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909)
- [Radford et al. (2019) — Language Models are Unsupervised Multitask Learners (GPT-2)](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)
- [Kudo (2018) — Subword Regularization: Improving Neural Network Translation Models with Multiple Subword Candidates](https://arxiv.org/abs/1804.10959)
