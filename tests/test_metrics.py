import numpy as np

from wm811k.metrics import plot_confusion, summarize


def test_summarize_known_case():
    y_true = np.array([0, 0, 0, 1, 1, 2])
    y_pred = np.array([0, 0, 1, 1, 1, 0])
    s = summarize(y_true, y_pred)
    assert s["accuracy"] == round(4 / 6, 6)
    assert s["per_class"]["none"]["precision"] == round(2 / 3, 6)
    assert s["per_class"]["Center"]["recall"] == 1.0
    assert s["per_class"]["Donut"]["f1"] == 0.0
    assert s["confusion"][0][:3] == [2, 1, 0]
    assert len(s["confusion"]) == 9 and all(len(r) == 9 for r in s["confusion"])
    # 9-class macro averages over all 9 (absent classes count as 0); 8-class drops "none"
    f_none, f_center = 2 * (2 / 3) * (2 / 3) / (4 / 3), 2 * (2 / 3) * 1 / (5 / 3)
    assert s["macro_f1_9"] == round((f_none + f_center) / 9, 6)
    assert s["macro_f1_8_defects"] == round(f_center / 8, 6)


def test_plot_confusion_writes_png(tmp_path):
    s = summarize(np.array([0, 1]), np.array([0, 0]))
    plot_confusion(s["confusion"], "t", tmp_path / "c.png")
    assert (tmp_path / "c.png").read_bytes()[:4] == b"\x89PNG"
