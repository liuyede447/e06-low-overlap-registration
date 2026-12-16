# SVC 与 SCVC 事后补跑方案

2026-12-15 写成。写的时候没有跑任何程序，没有下载任何代码或数据，也没有改正文。同日用户批准（原话“批准并下载”），随后做开跑前检查并锁定。锁定前的改动见文末第十一节。

## 一、先看这四点

1. **性质是事后、描述性。** V4、四个锁定场景和 KITTI 都已读过。E06 的参数、权重和已存结果一律不动，这次补跑不能用来确认任何主张。
2. **SVC 那边，跨零的可能性不小。** V2 上最强的 SVC 变体只比 E06 少 2.81 个百分点（区间 [0.00, 5.15]）。KITTI 上同池硬阈值只差 0.3 个百分点。
3. **SCVC 可能追平或超过 E06。** 它的 README 报告 3DLoMatch 上 FPFH 为 62.2–62.6%（1,726 对），E06 是 61.5%（1,781 对）。两边对数不同，不能直接比，但不能假定 E06 领先。FCGF 是 64.4–65.3% 对 75.9%。
4. **V4 上 SVC 会吃亏，原因已经知道。** 用同一条 2% 规则的 `line_fine`，在 V4 的 174 个近半转失败里有 110 个把正确位姿全部删掉。所以 V4 上就算领先，也只能说固定的 2% 没有迁移到 iPad LiDAR，不能说分级评分本身更好。

## 二、比较什么

主要比较三项，现在就定死，跑完不换。

| 编号 | 对照 | 回答的问题 | 数据 |
|---|---|---|---|
| A | **SVC 规则，同一批候选位姿**：按支持加重叠排序，取第一个通过双向 2% 视线检查的位姿 | 两种用扫描的规则，哪个选得准 | 6 组 |
| B | **SVC 原论文系统**：SC²-PCR 出 200 个假设，按内点数排序，再做视线检查 | 整套系统差多少 | 6 组 |
| C | **SCVC 官方系统**：作者代码从描述子跑到最终位姿 | 整套系统差多少 | 4 组 |

- A 用的是 V2 上最强的 SVC 变体，对 E06 最不利。它的排序借用了 E06 的支持项和重叠项，所以比的只是最后一步：分级扣分，还是 2% 一刀切。
- B 和 C 的输出各报两个数：原始位姿，以及做过同样五步密集精修的位姿。每组取召回较高的那个与 E06 比，两个数都写出来。这和 GeoTransformer 那次的规则一样。

只放补充材料的附加行：

- 同池“内点数 + SVC”；
- 同池“去重支持 + SVC”；
- 同池 SCVC 打分，直接调用官方的 `Pose_Verfication`，候选换成 E06 的精修池。官方代码用“票数最多的一类”作重叠下限的参照，这里换成支持最高的候选。这个函数是私有的，需要加一个访问入口，计算内容不改。

## 三、数据

| 组 | 对数 | E06 已存召回 | A、B | C |
|---|---:|---:|---|---|
| V4 低重叠，FPFH | 721 | 77.95% | 跑 | 跑 |
| 锁定 3DLoMatch，FPFH | 905 | 58.34% | 跑 | 跑 |
| 锁定 3DLoMatch，FCGF | 905 | 74.48% | 跑 | 跑 |
| 锁定 3DLoMatch，Predator | 905 | 79.34% | 跑 | 不跑 |
| 锁定 3DLoMatch，GeoTransformer | 905 | 80.88% | 跑 | 不跑 |
| KITTI 10–30 m，FPFH | 1,968 | 66.11% | 跑 | 跑 |

SCVC 不跑后两种匹配：作者只测过 FPFH 和 FCGF，GeoTransformer 的存档也只有匹配点对，没有逐点描述子。V4 高重叠 403 对只进补充表，不参与判定。

**各方法拿到的输入**

- **SVC：** 与 E06 完全相同的匹配（最多 5,000 条，原随机种子）和点云。距离容差用原论文的值，室内 0.1 m，KITTI 0.6 m。方向阈值 0.99997，遮挡上限 2%。不足 200 条匹配的对，假设数取匹配数。
- **B 用的 SC²-PCR 配置：** V4 和 3DLoMatch 用官方 `config_3DMatch.json`。KITTI 用官方 `config_KITTI.json`，坐标乘 6 还原成米，与存档的 KITTI 对照相同。
- **SCVC，3DLoMatch：** 用作者发布的 FPFH、FCGF 特征和作者的 3DMatch 参数。它的关键点和 E06 用的匹配文件不是同一份，正文会写明“各用自己的发布特征”。
- **SCVC，V4：** 按 V4 原脚本重算 FPFH，重算出的匹配必须与存档哈希一致。描述子参数就是 `extract_dev_fpfh.PARAMS`：体素 0.025 m，法向半径 0.10 m、最多 30 点，特征半径 0.25 m、最多 100 点。源点用 E06 那次抽到的同一批（最多 5,000 个），目标点用全部。配准参数用作者的 3DMatch 那套。
- **SCVC，KITTI：** 作者只发布了 10 m 基准的特征，10–30 m 需要自己重算 FPFH。参数现在定死：在存档的 0.3 m 关键点上算，法向半径 0.6 m、最多 30 点，特征半径 1.5 m、最多 100 点（体素的 2 倍和 5 倍，与 HyperGCT 官方脚本 `cal_fpfh.py` 相同；KITTI 10–30 m 的判据也出自 HyperGCT 论文）。照作者的入口把两边各抽到 5,000 点，用它原来的种子。点云用原始扫描，配准参数用作者的 KITTI 那套。第五节第 4 项检查不过时，这些数也不改，按第十节处理。

**SCVC 的片段顺序和位姿方向。** 作者的两个入口处理方式不同：KITTI 入口不取逆，3DMatch 入口把结果取逆再和 `gt.log` 比。开跑前逐对核对了 `gt.log`（`scripts/gtlog.py`）：3DLoMatch 的 1,781 对里，作者的片段顺序与我们**全部相反**，两份真值本身一致（最大差 0.001）。所以：

- **3DLoMatch：** 按作者的顺序，我们的第二片作 model，第一片作 scene，结果取逆后得到“第一片到第二片”。
- **V4 和 KITTI：** 第一片作 model，第二片作 scene，结果不取逆。

方向弄反会让召回接近 0，很容易误当成 SCVC 失败，因此第五节专门有一项检查。

## 四、SCVC 官方代码的情况

- 用 HEAD `18bed8dee4`。它和稿件引用的 `1dfef07c46` 相比，只改了第三方库、构建文件和 README，算法文件相同。跑完后引用改成实际使用的版本。
- 仓库**没有许可证**。只在本机运行，不再分发；公开仓库只放我们的驱动脚本、补丁和逐对结果。
- 原代码面向 Windows 和 VS2019，主程序里写死了路径。我另写一个驱动，直接调用它的配准类。算法文件只做能编译所必需的改动，每处都存成补丁。
- 代码会接收参考位姿，但我读过的配准流程没有用到它。驱动里干脆不传。
- README 的五次重复结果各不相同（FCGF 64.4–65.3%），说明有随机波动。所以**每对跑 3 次，第 1 次作主结果**，另外两次照报。

**需要下载的文件**

| 文件 | 来源 | 大小 |
|---|---|---:|
| SCVC 代码（`18bed8dee4`） | github.com/xingxuejun1989/SCVC | 约 1.6 MB |
| `benchmarks.7z` | 作者的 Google Drive | 519 KB |
| `FPFH.7z` | 同上 | 679.7 MB |
| `FCGF.7z` | 同上 | 494.9 MB |

KITTI 的特征包（3.65 GB 和 4.95 GB）只含 10 m 基准，不下载。

## 五、开跑前的检查

全部通过才锁定方案。锁定就是记下方案、脚本和代码的 sha256。调试只用四个已用于开发的场景、KITTI 10 m，以及第 5 项里那 20 对 V4 高重叠片段。

1. **SVC 代码没变：** 在 V2 上重跑，必须逐对复现 292、329、417、428、447。
2. **V4 输入：** 现有读取脚本只放行 348 对，需要新写一份覆盖 721 对的清单，沿用原来的哈希核对。
3. **KITTI 候选池：** 当时没有保存候选位姿，要重建。重建后的 E06 选择必须与存档成败标签逐对一致。不一致超过 5 对就停下来报告；5 对以内继续，并写明对数。
4. **SCVC 在 KITTI 10 m：** 554 对召回应不低于 98%（README 为 100%，判据为 5°、2 m），真值用 E06 的读取脚本给出的那份。
5. **SCVC 的方向：** 在四个开发场景上，同一次输出分别按作者的 `gt.log` 口径和 E06 的真值口径判成败，必须逐对一致。V4 没有外部参照，另取 20 对高重叠片段，确认召回不接近 0。
6. **试跑 20 对计时，** 把实际耗时告诉你，再跑完整数据。

**SCVC 能否复现公布数字。** 在作者口径的 1,726 对上，FPFH 应在 60.2–64.6%，FCGF 应在 62.4–67.3%，也就是 README 范围上下各放宽 2 个百分点。这一步含锁定场景，所以放在锁定方案之后，并且先只看 SCVC 自己的总召回，不看它和 E06 的差。达不到时：

- 只允许查编译和输入格式，不调算法参数；
- 仍达不到，结果照样进正文和补充表，旁边写明“我们的编译得到 X%，作者公布 Y%”，但 SCVC 不进摘要。

**失败怎么算：** 崩溃、超过 10 分钟或没有有效位姿，都算配准失败，并单独报数。每组主运行只有一次；中断后用同一条命令续跑，并记录中断。

## 六、统计和判定

- **量：** 逐对配对的召回差（E06 减对照），同时报救回和丢失的对数。
- **成功标准沿用原来的：** V4 和 3DLoMatch 为 15° 且 0.30 m。KITTI 为 5°，平移 1.2 m（10–20 m 档）或 1.8 m（20–30 m 档）。0–10 m 档不在主分析里，不跑。
- **95% 区间沿用原来的整组自助法，种子 2026：**
  - V4 按 42 个场景，10,000 次；
  - 锁定 3DLoMatch 按片段，5,000 次，只反映这四个场景内部的波动；
  - KITTI 按 68 个扫描组，10,000 次。
- **每一组的判定：** 区间下界大于 0 为领先，上界小于 0 为落后，其余为跨零。下界恰好等于 0 也算跨零。
- **整项的判定取最差的一组：** 有一组落后就用“落后”句；没有落后、但有一组跨零，就用“跨零”句；**全部领先才用“领先”句。** 这样不会只挑好看的数据集写。
- 主要比较共 16 个区间，不做多重比较校正，正文写明“未校正”。补充表另给校正后的区间，不改变判定。

## 七、预先写好的句子

脚本按上面的规则自动选句填数。以后只能改语法或缩短，不能删掉方向、数字和判定。`@` 开头的是占位符：`@m`、`@M` 为各组差值的最小和最大值，`@a`、`@b`、`@c` 为领先、跨零、落后的组数，`@S` 为组名，`@L`、`@H` 为区间端点，`@list` 为逐组列出的差值和区间。

### 正文：开头，三种情况通用

> After the analyses above, we ran two published full-scan methods post hoc on V4, the four locked 3DLoMatch scenes and KITTI at 10--30\,m. SVC is our implementation, because its authors released no code. SCVC is the authors' released code with their parameters. The intervals are not adjusted for multiple comparisons (Supplementary Section~S10).

### 正文：A，SVC 规则，同一批候选

**领先**
> On identical refined pools, we ranked poses by support and overlap and kept the first that passed SVC's two-way visibility check. E06 had higher recall in all six settings, by @m to @M\,pp. The smallest gain was on @S ($[@L, @H]$). Both rules share the support and overlap terms, so the difference lies in how they treat conflict. SVC's 2\% limit was not recalibrated for any sensor, and a calibrated limit remains untested.

**跨零**
> On identical refined pools, we ranked poses by support and overlap and kept the first that passed SVC's two-way visibility check. The interval included zero in @b of six settings (@list) and favored E06 in @a. Graded scoring therefore shows no consistent advantage over SVC's pass--fail check once both rules see the same scans and candidates.

**落后**
> On identical refined pools, we ranked poses by support and overlap and kept the first that passed SVC's two-way visibility check. This check had higher recall than E06 in @c of six settings (@list). In those settings, graded scoring was the worse way to use the scans.

### 正文：B，SVC 原论文系统

**领先**
> The published SVC pipeline, with 200 SC$^2$-PCR hypotheses, trailed E06 in all six settings by @m to @M\,pp. This is a difference between systems: candidate generation, refinement and selection all change.

**跨零**
> Against the published SVC pipeline, with 200 SC$^2$-PCR hypotheses, the interval included zero in @b of six settings (@list), so E06 shows no reliable system-level gain there.

**落后**
> The published SVC pipeline, with 200 SC$^2$-PCR hypotheses, had higher recall than E06 in @c of six settings (@list), although it examines only its own 200 unrefined hypotheses.

### 正文：C，SCVC 官方系统

**领先**
> SCVC reached lower recall than E06 in all four settings, by @m to @M\,pp. SCVC builds its own candidates, and on 3DLoMatch it uses its authors' released features, so this difference does not isolate pose selection.

**跨零**
> Against SCVC, the interval included zero in @b of four settings (@list), so E06 shows no reliable gain over this system there. SCVC builds its own candidates, and on 3DLoMatch it uses its authors' released features.

**落后**
> SCVC had higher recall than E06 in @c of four settings (@list). E06 is therefore not the stronger full-scan system in those settings. SCVC builds its own candidates, and on 3DLoMatch it uses its authors' released features.

### 摘要：A 一句，C 一句

B 不进摘要。它换了候选生成方式，差距不能归给选姿规则；如果只挑差距大的 B 写，会误导读者。

| 判定 | A：SVC 规则 | C：SCVC 系统 |
|---|---|---|
| 领先 | Post hoc, E06 exceeded our implementation of the SVC visibility check, with its original 2\% limit, on the same poses in all six settings (@m to @M points). | It also exceeded the released SCVC system in all four settings tested, by @m to @M points. |
| 跨零 | Post hoc, E06 showed no reliable gain over our implementation of the SVC visibility check on the same poses in @b of six settings (@m to @M points). | Against the released SCVC system, it showed no reliable gain in @b of four settings (@m to @M points). |
| 落后 | Post hoc, our implementation of the SVC visibility check beat E06 on the same poses in @c of six settings (E06 minus SVC: @m to @M points). | The released SCVC system beat E06 in @c of four settings (E06 minus SCVC: @m to @M points). |

A 的领先句写明“我们的实现”和“原来的 2% 上限”，不说比 SVC 更优。

既有落后又有跨零或领先的组时，用“落后”句，正文和摘要都在句尾补上其余组数，例如 `; E06 led in @a and @b were inconclusive`。C 同样处理。

### 结论

- **领先：** 不加句子。
- **跨零：** Against SVC's pass--fail check on the same poses, a post hoc comparison found no consistent gain from graded scoring.
- **落后：** In a post hoc comparison on the same poses, SVC's pass--fail check outperformed graded scoring in @c of six settings.
- **SCVC 落后时另加：** The released SCVC system outperformed E06 in @c of four settings.

## 八、等你说改正文时，要一起改的地方

正文这两天由另一个会话在改，我写方案的几分钟里它又变了一次，所以这里按原句定位，不写行号。

| 位置 | 现在的话 | 跑完后 |
|---|---|---|
| 局限 | “SVC was reimplemented on V2 only, and SCVC and MHopReg were not run.” | “SVC was run from our own implementation and SCVC from its public code, both post hoc; MHopReg was not run.” |
| 局限 | “SCVC has public code but was not on any frozen comparator list” | 保留后半句，它仍然属实 |
| 5.3 节 | V2 上的 SVC 阶梯（292、329、417、447、465） | 保留 +2.81 pp、[0.00, 5.15]，其余移到补充材料 |
| 补充材料 | “we did not run the original SVC, SCVC or MHopReg” | 改成实际情况 |
| 补充材料 | 无 | 新增 S10：16 个区间、救回和丢失对数、附加行、三次重复、偏离记录 |
| A 落后时 | 标题、亮点和贡献里任何暗示分级评分更好的话 | 列出来交你决定 |

**字数：** 现行正文 7,085 词，离 7,500 的上限约 400 词；新段落约 160–200 词，加上逐组数字约 250 词，放得下。摘要按空格数是 206 词，两句约 40–50 词，会贴近 250 词上限，落笔时按期刊口径重数。超了就删摘要里 GeoTransformer 救回 57 对、丢失 3 对那句，这两个数正文里有。

投稿包、亮点、投稿信和公开仓库也都等你单独说了再动。

## 九、耗时和产物

- **SVC：** A 和 B 共 12,618 对次。视线检查的单对耗时没有可靠记录，全部候选都被拒时最慢，试跑后告诉你。
- **KITTI 候选池重建：** 上次含全部对照时每对约 1.2 秒，1,968 对估计不超过 40 分钟。
- **SCVC：** 作者报告每对约 1.2 秒。3 次重复共约 2 万对次，按作者的机器约 7 小时；本机更慢还是更快没有依据，试跑后告诉你。

产物都放在 `06_experiments/2026-12-15_fullscan-baselines/`：实验记录、锁定哈希、驱动和补丁、逐对结果、统计表和自动选出的句子。跑完后，另写一份独立脚本从逐对结果重算所有差值和区间。

## 十、SCVC 跑不起来怎么办

编译不过，或者同一个崩溃修两次仍不过，就停下来告诉你卡在哪里，不自行重写一个 SCVC 顶替。SVC 部分照常进行。正文写“public code could not be run”并说明原因。

## 十一、批准之后、锁定之前的改动

都发生在看到任何一组主要比较的结果之前。

1. **3DLoMatch 的片段顺序。** 原方案写“三个数据集都以第一片作 model、不取逆”。核对作者的 `gt.log` 后发现顺序全部相反，改为按作者的顺序送入再取逆。V4 和 KITTI 不变。
2. **SCVC 的编译改动。** 原方案说每处改动都存成补丁。实际有三行：两处函数参数加 `const`（g++ 不接受 MSVC 的写法），以及自带的旧版 FLANN 有一行返回了局部变量的引用，在 g++ 下会崩溃，按 FLANN 后来版本的写法修好。算法和参数没有改。
3. **第 5 项检查的规模。** 四个开发场景各取每 10 对中的 1 对（FPFH、FCGF 各 88 对，每对 3 次），不是全部 876 对。全部 876 对在主运行里跑，用来核对作者公布的总召回。
4. **计时。** 用检查运行的实际耗时代替单独的 20 对试跑。
