
import subprocess
import sys


commands = [
    [
        sys.executable, "test_scripts/test_sauim.py",
        "--model", "runs/detect/justbird_linear_v1_train/weights/best.pt",
        "--conf", "0.352",
        "--name", "justbird_linear_v1_test",
    ],
    [
        sys.executable, "test_scripts/test_sauim_predict.py",
        "--model", "runs/detect/justbird_linear_v1_train/weights/best.pt",
        "--conf", "0.352",
        "--output_dir", "runs/custom_metrics_justbird_test",
    ],

    [
        sys.executable, "test_scripts/test_sauim.py",
        "--model", "runs/detect/justbird_linear_v1_train_augmentations_v1/weights/best.pt",
        "--conf", "0.424",
        "--name", "justbird_linear_v1_test_augmentations_v1",
    ],
    [
        sys.executable, "test_scripts/test_sauim_predict.py",
        "--model", "runs/detect/justbird_linear_v1_train_augmentations_v1/weights/best.pt",
        "--conf", "0.424",
        "--output_dir", "runs/custom_metrics_justbird_test_augmentations_v1",
    ],

    [
        sys.executable, "test_scripts/test_sauim.py",
        "--model", "runs/detect/justbird_linear_v1_train_augmentations_v2/weights/best.pt",
        "--conf", "0.219",
        "--name", "justbird_linear_v1_test_augmentations_v2",
    ],
    [
        sys.executable, "test_scripts/test_sauim_predict.py",
        "--model", "runs/detect/justbird_linear_v1_train_augmentations_v2/weights/best.pt",
        "--conf", "0.219",
        "--output_dir", "runs/custom_metrics_justbird_test_augmentations_v2",
    ],

    [
        sys.executable, "test_scripts/test_sauim.py",
        "--model", "runs/detect/justbird_linear_v1_train_augmentations_v3/weights/best.pt",
        "--conf", "0.226",
        "--name", "justbird_linear_v1_test_augmentations_v3",
    ],
    [
        sys.executable, "test_scripts/test_sauim_predict.py",
        "--model", "runs/detect/justbird_linear_v1_train_augmentations_v3/weights/best.pt",
        "--conf", "0.226",
        "--output_dir", "runs/custom_metrics_justbird_test_augmentations_v3",
    ],

    [
        sys.executable, "test_scripts/test_sauim.py",
        "--model", "runs/detect/justbird_linear_v1_train_augmentations_v4/weights/best.pt",
        "--conf", "0.458",
        "--name", "justbird_linear_v1_test_augmentations_v4",
    ],
    [
        sys.executable, "test_scripts/test_sauim_predict.py",
        "--model", "runs/detect/justbird_linear_v1_train_augmentations_v4/weights/best.pt",
        "--conf", "0.458",
        "--output_dir", "runs/custom_metrics_justbird_test_augmentations_v4",
    ],

    [
        sys.executable, "test_scripts/test_sauim.py",
        "--model", "runs/detect/justbird_linear_v1_train_augmentations_v5/weights/best.pt",
        "--conf", "0.388",
        "--name", "justbird_linear_v1_test_augmentations_v5",
    ],
    [
        sys.executable, "test_scripts/test_sauim_predict.py",
        "--model", "runs/detect/justbird_linear_v1_train_augmentations_v5/weights/best.pt",
        "--conf", "0.388",
        "--output_dir", "runs/custom_metrics_justbird_test_augmentations_v5",
    ],

    [
        sys.executable, "test_scripts/test_sauim.py",
        "--model", "runs/detect/yolo11s_scratch_v1_train/weights/best.pt",
        "--conf", "0.507",
        "--name", "yolo11s_scratch_v1_test",
    ],
    [
        sys.executable, "test_scripts/test_sauim_predict.py",
        "--model", "runs/detect/yolo11s_scratch_v1_train/weights/best.pt",
        "--conf", "0.507",
        "--output_dir", "runs/custom_metrics_yolo11s_test",
    ],

    [
        sys.executable, "test_scripts/test_sauim.py",
        "--model", "runs/detect/yolo12m_scratch_v1_train/weights/best.pt",
        "--conf", "0.455",
        "--name", "yolo12m_scratch_v1_test",
    ],
    [
        sys.executable, "test_scripts/test_sauim_predict.py",
        "--model", "runs/detect/yolo12m_scratch_v1_train/weights/best.pt",
        "--conf", "0.455",
        "--output_dir", "runs/custom_metrics_yolo12m_test",
    ],

    [
        sys.executable, "test_scripts/test_sauim.py",
        "--model", "runs/detect/yolo12n_scratch_v1_train/weights/best.pt",
        "--conf", "0.621",
        "--name", "yolo12n_scratch_v1_test",
    ],
    [
        sys.executable, "test_scripts/test_sauim_predict.py",
        "--model", "runs/detect/yolo12n_scratch_v1_train/weights/best.pt",
        "--conf", "0.621",
        "--output_dir", "runs/custom_metrics_yolo12n_test",
    ],

    [
        sys.executable, "test_scripts/test_sauim.py",
        "--model", "runs/detect/yolo12s_scratch_v1_train/weights/best.pt",
        "--conf", "0.295",
        "--name", "yolo12s_scratch_v1_test",
    ],
    [
        sys.executable, "test_scripts/test_sauim_predict.py",
        "--model", "runs/detect/yolo12s_scratch_v1_train/weights/best.pt",
        "--conf", "0.295",
        "--output_dir", "runs/custom_metrics_yolo12s_test",
    ],

    [
        sys.executable, "test_scripts/test_sauim.py",
        "--model", "runs/detect/yolo26m_scratch_v1_train/weights/best.pt",
        "--conf", "0.515",
        "--name", "yolo26m_scratch_v1_test",
    ],
    [
        sys.executable, "test_scripts/test_sauim_predict.py",
        "--model", "runs/detect/yolo26m_scratch_v1_train/weights/best.pt",
        "--conf", "0.515",
        "--output_dir", "runs/custom_metrics_yolo26m_test",
    ],

    [
        sys.executable, "test_scripts/test_sauim.py",
        "--model", "runs/detect/yolo26n_scratch_v1_train/weights/best.pt",
        "--conf", "0.239",
        "--name", "yolo26n_scratch_v1_test",
    ],
    [
        sys.executable, "test_scripts/test_sauim_predict.py",
        "--model", "runs/detect/yolo26n_scratch_v1_train/weights/best.pt",
        "--conf", "0.239",
        "--output_dir", "runs/custom_metrics_yolo26n_test",
    ],

    [
        sys.executable, "test_scripts/test_sauim.py",
        "--model", "runs/detect/yolo26s_scratch_v1_train/weights/best.pt",
        "--conf", "0.597",
        "--name", "yolo26s_scratch_v1_test",
    ],
    [
        sys.executable, "test_scripts/test_sauim_predict.py",
        "--model", "runs/detect/yolo26s_scratch_v1_train/weights/best.pt",
        "--conf", "0.597",
        "--output_dir", "runs/custom_metrics_yolo26s_test",
    ],
]

for i, command in enumerate(commands, start=1):
    print(f"\n{'=' * 60}")
    print(f"Executing test {i}/{len(commands)}")
    print(" ".join(command))
    print(f"{'=' * 60}\n")

    subprocess.run(command, check=True)

print("\nAll tests completed successfully!")
