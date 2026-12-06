# 山猫 S10 低速轮腿协调仿真

此包复现 `+0.05 m/s` 前进、`+0.05 m/s` 左移和 `+0.05 rad/s` 左转三个平地单轴工况。每个工况以同一初态、同一公开策略、同一 PD 参数分别运行原版和显式协调版。协调器使用 MuJoCo 位姿和轮载，面向仿真验证。

## 仿真结果

各轴指令独立下发 8 秒。表中的速度取第 2–8 秒的 300 个样本。

| 指令 | 原版均值 | 协调版均值 |
| --- | ---: | ---: |
| 前进 +0.05 m/s | +0.012276 m/s | +0.049900 m/s |
| 左移 +0.05 m/s | +0.000051 m/s | +0.058265 m/s |
| 左转 +0.05 rad/s | −0.005720 rad/s | +0.045153 rad/s |

[三轴原版与协调版 GIF](s10_lateral_sim_trial/s10-all-low-speed-comparison.gif) · [下载已验证的复现包](s10-low-speed-sim.zip?raw=true)

黑白控制框图标出原策略动作映射、接触轮速计算、低速目标融合和关节 PD 的控制律。PPO 与协调层每 20 ms 更新一次，关节 PD 每 1 ms 计算一次力矩。

![S10 控制框图](s10_lateral_sim_trial/s10-control-block-diagram.png)

## 环境和基线

验证环境为 Windows x64、Python 3.12.7、MuJoCo 3.5.0、ONNX Runtime 1.31.1、NumPy 2.4.2、SciPy 1.17.1、Pillow 12.1.1。Pillow 用于生成 GIF，复算速度数据使用 CPU。

从此 README 所在目录运行以下命令，使 `sdk_deploy` 与 `s10_lateral_sim_trial` 同级。仿真从官方 SDK 读取 S10 的 MJCF、网格和原始 ONNX。

```text
git clone https://github.com/DeepRoboticsLab/sdk_deploy.git
git -C sdk_deploy checkout aebe93a7db39ecfec01af40ba269b8456b733d94
python -m pip install -r requirements.txt
```

原策略位于 `sdk_deploy/src/S10_sdk_deploy/policy/policy.onnx`，SHA-256 为 `92db62c118c4ebad3da8bfedb89691f8caae8803966b472b4ce541e1a32f2d0d`。SDK 的许可声明见包内 `LICENSE-sdk_deploy.txt`，上游资产从指定提交获取。 [官方 SDK 基线](https://github.com/DeepRoboticsLab/sdk_deploy/tree/aebe93a7db39ecfec01af40ba269b8456b733d94)

## 运行三个对照工况

```text
python s10_lateral_sim_trial/compare.py --command 0.05 0 0 --duration 8 --capture-states --output-dir replay/forward
python s10_lateral_sim_trial/compare.py --command 0 0.05 0 --duration 8 --capture-states --output-dir replay/lateral
python s10_lateral_sim_trial/compare.py --command 0 0 0.05 --duration 8 --capture-states --output-dir replay/yaw
```

`--command` 的三个分量依次为机体系前进速度、左移速度（m/s）和偏航角速度（rad/s）。物理步长为 1 ms，策略周期为 20 ms。仿真先以零指令站立 4 秒，再执行 8 秒固定指令。均值取指令下发后第 2–8 秒的 300 次策略采样，累计位移在起始航向坐标系中计算。

参考结果分别在 `s10_lateral_sim_trial/results_forward`、`s10_lateral_sim_trial/results` 和 `s10_lateral_sim_trial/results_yaw`。`summary.json` 记录两版指标，CSV 记录机体速度、关节目标与反馈、力矩和轮载，NPZ 保存回放状态。

可另用固定 `1 m/s` 前进指令检查旁路行为。两版从相同站立初态独立启动，CSV 逐样本一致。此工况的输入在全程保持固定。

```text
python s10_lateral_sim_trial/compare.py --command 1 0 0 --duration 8 --output-dir replay/forward-1mps
```

## 三轴扫速

沿用相同平地模型、站立初态、预热时间和采样窗口。三个方向分别运行 25 个正向固定指令，由 `0.05` 到 `1.00`，常规间隔 `0.05`，并在 `0.075` 门限附近加密。线速度单位为 m/s，偏航角速度单位为 rad/s。共 75 组原版与协调版配对试验。

门限外的 63 组配对中，两版采样记录逐点一致。门限内每轴有 4 个测点，协调版对应轴的 RMSE 均低于原版。侧移均值仍偏高，偏航均值仍偏低。门限两侧相邻测点的跟踪均值发生突变。

```text
python s10_lateral_sim_trial/speed_sweep.py --output replay/speed-sweep.csv
```

[扫速 CSV](s10_lateral_sim_trial/speed-sweep.csv)记录对应轴均值、相对跟踪偏差、标准差、RMSE、三轴响应、最低机身高度、最大横滚或俯仰绝对角及两版采样逐点比较。速度指令以 SI 单位直接送入仿真策略观测。默认 SDK 键盘路径的策略输入上限为左移 `0.30 m/s` 和转向 `0.60 rad/s`，超出对应范围的测点用于仿真输入扫描。每个工况从站立开始，运动中阶跃切换需另行验证。

## 生成三轴 GIF

在有可用 OpenGL 渲染上下文的环境下，可从复跑结果重建 GIF。

```text
python s10_lateral_sim_trial/render_all.py --forward-dir replay/forward --lateral-dir replay/lateral --yaw-dir replay/yaw --output replay/s10-all-low-speed-comparison.gif
```

包内 `s10_lateral_sim_trial/s10-all-low-speed-comparison.gif` 提供既有回放。验证范围为平地仿真，跨模式切换和真机状态估计、越障、步态及电机温升仍待验证。
