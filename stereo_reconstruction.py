import argparse
import glob
import os
from pathlib import Path

import cv2
import numpy as np


def sorted_images(folder: str):
    exts = ("*.png", "*.jpg", "*.jpeg", "*.bmp", "*.tif", "*.tiff")
    files = []
    for ext in exts:
        files.extend(glob.glob(str(Path(folder) / ext)))
    return sorted(files)


def ensure_dir(path: str):
    Path(path).mkdir(parents=True, exist_ok=True)


def rotate_clockwise(image):
    return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)


def rotate_counterclockwise(image):
    return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)


def normalize_pair_orientation(left_img, right_img):
    left_height, left_width = left_img.shape[:2]
    right_height, right_width = right_img.shape[:2]

    left_landscape = left_width >= left_height
    right_landscape = right_width >= right_height

    if left_landscape and not right_landscape:
        left_img = rotate_clockwise(left_img)
    elif not left_landscape and right_landscape:
        right_img = rotate_clockwise(right_img)

    return left_img, right_img


def resize_pair_to_common_size(left_img, right_img):
    left_height, left_width = left_img.shape[:2]
    right_height, right_width = right_img.shape[:2]

    if (left_width, left_height) == (right_width, right_height):
        return left_img, right_img

    target_width = min(left_width, right_width)
    target_height = min(left_height, right_height)
    target_size = (target_width, target_height)

    left_resized = cv2.resize(left_img, target_size, interpolation=cv2.INTER_AREA)
    right_resized = cv2.resize(right_img, target_size, interpolation=cv2.INTER_AREA)
    return left_resized, right_resized


def find_chessboard_points(gray_image, board_size):
    if hasattr(cv2, "findChessboardCornersSB"):
        found, corners = cv2.findChessboardCornersSB(gray_image, board_size)
        if found:
            return found, corners.astype(np.float32)

    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
    found, corners = cv2.findChessboardCorners(gray_image, board_size, flags)
    return found, corners


def pair_images(left_files, right_files):
    count = min(len(left_files), len(right_files))
    return list(zip(left_files[:count], right_files[:count]))


def collect_chessboard_points(left_files, right_files, board_size, square_size):
    objp = np.zeros((board_size[0] * board_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0 : board_size[0], 0 : board_size[1]].T.reshape(-1, 2)
    objp *= float(square_size)

    object_points = []
    image_points_left = []
    image_points_right = []
    image_size = None

    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        50,
        1e-4,
    )
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE

    for left_path, right_path in pair_images(left_files, right_files):
        left_img = cv2.imread(left_path)
        right_img = cv2.imread(right_path)
        if left_img is None or right_img is None:
            continue

        left_img, right_img = normalize_pair_orientation(left_img, right_img)
        left_img, right_img = resize_pair_to_common_size(left_img, right_img)

        gray_left = cv2.cvtColor(left_img, cv2.COLOR_BGR2GRAY)
        gray_right = cv2.cvtColor(right_img, cv2.COLOR_BGR2GRAY)
        image_size = gray_left.shape[::-1]

        found_left, corners_left = find_chessboard_points(gray_left, board_size)
        found_right, corners_right = find_chessboard_points(gray_right, board_size)

        if not (found_left and found_right):
            continue

        if corners_left.ndim == 2:
            corners_left = corners_left.reshape(-1, 1, 2)
        if corners_right.ndim == 2:
            corners_right = corners_right.reshape(-1, 1, 2)

        corners_left = cv2.cornerSubPix(gray_left, corners_left, (11, 11), (-1, -1), criteria)
        corners_right = cv2.cornerSubPix(gray_right, corners_right, (11, 11), (-1, -1), criteria)

        object_points.append(objp)
        image_points_left.append(corners_left)
        image_points_right.append(corners_right)

    return object_points, image_points_left, image_points_right, image_size


def calibrate_stereo(left_files, right_files, board_size=(9, 6), square_size=0.025):
    object_points, image_points_left, image_points_right, image_size = collect_chessboard_points(
        left_files, right_files, board_size, square_size
    )

    if len(object_points) < 5:
        raise RuntimeError(
            f"有效标定图片对太少，当前只有 {len(object_points)} 对。请补充清晰的棋盘格双目照片。"
        )

    assert image_size is not None

    rms_left, camera_matrix_left, dist_left, _, _ = cv2.calibrateCamera(
        object_points, image_points_left, image_size, None, None
    )
    rms_right, camera_matrix_right, dist_right, _, _ = cv2.calibrateCamera(
        object_points, image_points_right, image_size, None, None
    )

    stereo_flags = cv2.CALIB_FIX_INTRINSIC
    criteria = (
        cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
        100,
        1e-5,
    )
    rms_stereo, _, _, _, _, rotation, translation, essential, fundamental = cv2.stereoCalibrate(
        object_points,
        image_points_left,
        image_points_right,
        camera_matrix_left,
        dist_left,
        camera_matrix_right,
        dist_right,
        image_size,
        criteria=criteria,
        flags=stereo_flags,
    )

    rectify_left, rectify_right, proj_left, proj_right, Q, roi_left, roi_right = cv2.stereoRectify(
        camera_matrix_left,
        dist_left,
        camera_matrix_right,
        dist_right,
        image_size,
        rotation,
        translation,
        alpha=0,
    )

    map_left_x, map_left_y = cv2.initUndistortRectifyMap(
        camera_matrix_left, dist_left, rectify_left, proj_left, image_size, cv2.CV_32FC1
    )
    map_right_x, map_right_y = cv2.initUndistortRectifyMap(
        camera_matrix_right, dist_right, rectify_right, proj_right, image_size, cv2.CV_32FC1
    )

    return {
        "image_size": image_size,
        "camera_matrix_left": camera_matrix_left,
        "dist_left": dist_left,
        "camera_matrix_right": camera_matrix_right,
        "dist_right": dist_right,
        "rotation": rotation,
        "translation": translation,
        "essential": essential,
        "fundamental": fundamental,
        "rectify_left": rectify_left,
        "rectify_right": rectify_right,
        "proj_left": proj_left,
        "proj_right": proj_right,
        "Q": Q,
        "map_left_x": map_left_x,
        "map_left_y": map_left_y,
        "map_right_x": map_right_x,
        "map_right_y": map_right_y,
        "roi_left": roi_left,
        "roi_right": roi_right,
        "rms_left": rms_left,
        "rms_right": rms_right,
        "rms_stereo": rms_stereo,
        "board_size": board_size,
        "square_size": square_size,
    }


def save_calibration(path: str, data: dict):
    np.savez_compressed(path, **data)


def load_calibration(path: str):
    data = np.load(path, allow_pickle=True)
    return {key: data[key] for key in data.files}


def make_disparity(left_rectified, right_rectified):
    gray_left = cv2.cvtColor(left_rectified, cv2.COLOR_BGR2GRAY)
    gray_right = cv2.cvtColor(right_rectified, cv2.COLOR_BGR2GRAY)

    min_disp = 0
    num_disp = 16 * 10
    block_size = 7

    matcher = cv2.StereoSGBM_create(
        minDisparity=min_disp,
        numDisparities=num_disp,
        blockSize=block_size,
        P1=8 * 3 * block_size * block_size,
        P2=32 * 3 * block_size * block_size,
        disp12MaxDiff=1,
        uniquenessRatio=15,
        speckleWindowSize=150,
        speckleRange=2,
        preFilterCap=31,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )

    disparity = matcher.compute(gray_left, gray_right).astype(np.float32) / 16.0
    disparity[disparity < 0] = np.nan

    valid = np.isfinite(disparity)
    if np.any(valid):
        disparity_filled = np.nan_to_num(disparity, nan=0.0)
        disparity_filtered = cv2.medianBlur(disparity_filled, 5)
        disparity[valid] = disparity_filtered[valid]

    return disparity


def filter_point_cloud(points, colors):
    mask = np.isfinite(points[:, 2]) & (points[:, 2] > 0)
    points = points[mask]
    colors = colors[mask]

    if len(points) == 0:
        return points, colors

    z = points[:, 2]
    lower = np.percentile(z, 5)
    upper = np.percentile(z, 95)
    depth_mask = (z >= lower) & (z <= upper)

    points = points[depth_mask]
    colors = colors[depth_mask]
    return points, colors


def save_ply(path: str, points, colors):
    mask = np.isfinite(points[:, 2])
    points = points[mask]
    colors = colors[mask]

    with open(path, "w", encoding="utf-8") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("end_header\n")
        for point, color in zip(points, colors):
            f.write(
                f"{point[0]} {point[1]} {point[2]} {int(color[2])} {int(color[1])} {int(color[0])}\n"
            )


def reconstruct_scene(calibration_path: str, left_image: str, right_image: str, out_dir: str):
    ensure_dir(out_dir)
    calib = load_calibration(calibration_path)

    left = cv2.imread(left_image)
    right = cv2.imread(right_image)
    if left is None or right is None:
        raise RuntimeError("无法读取场景双目图片，请检查路径。")

    left, right = normalize_pair_orientation(left, right)
    left, right = resize_pair_to_common_size(left, right)

    left_rectified = cv2.remap(
        left,
        calib["map_left_x"],
        calib["map_left_y"],
        cv2.INTER_LINEAR,
    )
    right_rectified = cv2.remap(
        right,
        calib["map_right_x"],
        calib["map_right_y"],
        cv2.INTER_LINEAR,
    )

    disparity = make_disparity(left_rectified, right_rectified)
    points_3d = cv2.reprojectImageTo3D(np.nan_to_num(disparity, nan=0.0), calib["Q"])
    colors = cv2.cvtColor(left_rectified, cv2.COLOR_BGR2RGB)

    mask = np.isfinite(disparity) & (disparity > 0)
    output_points = points_3d[mask]
    output_colors = colors[mask]
    output_points, output_colors = filter_point_cloud(output_points, output_colors)

    cv2.imwrite(str(Path(out_dir) / "left_rectified.png"), left_rectified)
    cv2.imwrite(str(Path(out_dir) / "right_rectified.png"), right_rectified)

    disp_vis = cv2.normalize(np.nan_to_num(disparity, nan=0.0), None, 0, 255, cv2.NORM_MINMAX)
    disp_vis = disp_vis.astype(np.uint8)
    disp_color = cv2.applyColorMap(disp_vis, cv2.COLORMAP_TURBO)
    cv2.imwrite(str(Path(out_dir) / "disparity.png"), disp_color)

    save_ply(str(Path(out_dir) / "point_cloud.ply"), output_points, output_colors)

    print(f"三维点数量: {len(output_points)}")
    print(f"输出目录: {out_dir}")


def cmd_calibrate(args):
    left_files = sorted_images(args.left_dir)
    right_files = sorted_images(args.right_dir)
    if not left_files or not right_files:
        raise RuntimeError("未找到标定图片，请检查左右文件夹。")

    calibration = calibrate_stereo(
        left_files,
        right_files,
        board_size=(args.board_cols, args.board_rows),
        square_size=args.square_size,
    )
    ensure_dir(os.path.dirname(args.output) or ".")
    save_calibration(args.output, calibration)

    print("标定完成")
    print(f"左相机重投影误差: {calibration['rms_left']:.6f}")
    print(f"右相机重投影误差: {calibration['rms_right']:.6f}")
    print(f"双目标定误差: {calibration['rms_stereo']:.6f}")
    print(f"标定文件已保存到: {args.output}")


def cmd_reconstruct(args):
    reconstruct_scene(args.calibration, args.left_image, args.right_image, args.out_dir)


def build_parser():
    parser = argparse.ArgumentParser(description="双目手机照片标定与三维重建")
    subparsers = parser.add_subparsers(dest="command", required=True)

    calibrate_parser = subparsers.add_parser("calibrate", help="双目标定")
    calibrate_parser.add_argument("--left-dir", required=True, help="左相机标定图片文件夹")
    calibrate_parser.add_argument("--right-dir", required=True, help="右相机标定图片文件夹")
    calibrate_parser.add_argument("--board-cols", type=int, default=9, help="棋盘格内角点列数")
    calibrate_parser.add_argument("--board-rows", type=int, default=6, help="棋盘格内角点行数")
    calibrate_parser.add_argument("--square-size", type=float, default=0.025, help="棋盘格单格边长，单位米")
    calibrate_parser.add_argument("--output", required=True, help="保存的标定参数文件 .npz")
    calibrate_parser.set_defaults(func=cmd_calibrate)

    reconstruct_parser = subparsers.add_parser("reconstruct", help="三维重建")
    reconstruct_parser.add_argument("--calibration", required=True, help="标定参数文件 .npz")
    reconstruct_parser.add_argument("--left-image", required=True, help="左视图场景图片")
    reconstruct_parser.add_argument("--right-image", required=True, help="右视图场景图片")
    reconstruct_parser.add_argument("--out-dir", required=True, help="输出目录")
    reconstruct_parser.set_defaults(func=cmd_reconstruct)

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
