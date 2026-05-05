import pandas as pd
import random
from pathlib import Path

random.seed(42)

data = []

for _ in range(1000):
    study_time = random.randint(0, 10)
    attendance = random.randint(50, 100)
    homework = random.randint(40, 100)
    sleep = random.randint(4, 9)
    phone = random.randint(1, 8)
    stress = random.randint(1, 10)

    # 加一点噪声，让数据更接近真实情况
    noise = random.uniform(-10, 10)

    score = (
        study_time * 2
        + attendance * 0.3
        + homework * 0.3
        + sleep * 2
        - phone * 1.5
        - stress * 1.2
        + noise
    )

    passed = 1 if score > 50 else 0

    data.append([
        study_time, attendance, homework, sleep, phone, stress, passed
    ])

df = pd.DataFrame(
    data,
    columns=[
        "study_time",
        "attendance",
        "homework",
        "sleep",
        "phone",
        "stress",
        "pass"
    ]
)

project_root = Path(__file__).resolve().parent.parent
data_dir = project_root / "data"
data_dir.mkdir(exist_ok=True)

output_path = data_dir / "student_exam_data.csv"
df.to_csv(output_path, index=False, encoding="utf-8")

print(f"数据已生成：{output_path}")
print(df.head())
print("\n数据形状：", df.shape)