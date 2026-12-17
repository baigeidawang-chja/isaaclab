# Cobra Flex 4F-1 / 4F-2 本机接续点



2026-12-17T07:11:32.845948+08:00

数据：/media/chja/CE54D158C95990271/IsaacLabTrainingData/cobra_flex_risk_night/20261217_050151_4F1_reset

原始授权：instructions.md；封存：seal.sha256。不要重训已核验分支，不把训练覆盖当成闭环成功。

工程已核验：history, start, check, risk, rules, tests, train_HP, play_HP, train_H, play_H, train_S, play_S, stress, main, audit, figures

失败保留：['train_HP_01']

未启动/不适用：{'train_HPP': 'Insufficient remaining time for an entire additional trial and audit', 'play_HPP': 'No trained model', 'train_HP43': 'Insufficient remaining time for an entire additional trial and audit', 'play_HP43': 'No trained model', 'train_HP44': 'Insufficient remaining time for an entire additional trial and audit', 'play_HP44': 'No trained model', 'train_Clean': 'Insufficient remaining time for an entire additional trial and audit', 'play_Clean': 'No trained model'}

已结束，等待外部审核。没有后续启动命令。

逐项哈希、实际执行命令和退出状态见外盘 state.json 和分支目录。

本轮结束。修订后正式 44 条；H+、H、S 在 O070 均无请求。主矩阵接触 3/21、配对 0/21、盲测 0。M10 早报但保持中断。4F-2 未准入，没有恢复训练或物理后撤。首次训练批次因资产父层与根刚体复位不符隔离，未修订的 H+P/43/44/Clean 不能用于正式比较。

审核入口：[实验报告](agent/experiments/2026-12-17_cobra_flex_4F1_overnight.md)、[轻量包](agent/results/cobra_flex/20261217_001004_4F1/README.md)。详见 diagnosis_02/starts.csv、revision02.json、final_suite/exit.json。未获新授权不再启动物理实验。
