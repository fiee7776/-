# 双目手机照片标定与三维重建

这套程序适合你的作业流程：先用双目手机拍棋盘格进行标定，再用同样的左右相机拍场景图做三维重建。

## 目录建议

```text
data/
  calib/
    left/
    right/
  scene/
    left/
    right/
output/
```

左右文件夹里的图片数量尽量一致，文件名顺序要能对应。

## 第一步：双目标定

```bash
python stereo_reconstruction.py calibrate --left-dir data/calib/left --right-dir data/calib/right --board-cols 8 --board-rows 6 --square-size 0.25 --output output/calibration.npz
```

说明：
- `board-cols` 和 `board-rows` 是棋盘格内角点数，不是方格数。
- `square-size` 是棋盘格单格边长，单位要用米；你这次填的是 25cm，所以对应 `0.25`。
- 这批图片里左右分辨率不一样，程序会自动统一到同一尺寸后再处理。
- 如果你的棋盘格实际方向是 6x8，也可以改回去试，但这批图我已经确认 8x6 更合适。

## 第二步：三维重建

```bash
python stereo_reconstruction.py reconstruct --calibration output/calibration.npz --left-image data/scene/left/001.jpg --right-image data/scene/right/001.jpg --out-dir output/reconstruction
```

输出内容：
- `left_rectified.png`：左图校正结果
- `right_rectified.png`：右图校正结果
- `disparity.png`：视差图
- `point_cloud.ply`：三维点云，可用 MeshLab / CloudCompare 打开

如果你想直接复用我这次跑通的结果，标定文件在 `output/calibration_fixed.npz`，重建结果在 `output/reconstruction_fixed_001`。

## 你做作业时的顺序

1. 先拍 10 到 20 组棋盘格左右图，角度和距离尽量变化。
2. 跑标定，检查重投影误差是否合理。
3. 再拍目标场景的左右图。
4. 跑重建，保存视差图和点云截图放进 PPT。

## 备注

如果你希望我继续，我可以直接帮你补一份作业报告提纲和 PPT 页结构，按照你这门课的要求来写。
