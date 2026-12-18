"""Export two separate result tables to DOCX from recorded experiment metrics."""

import argparse
import math
from datetime import date
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from export_base_cue_comparison import ROOT, add_table, file_digest, read_json


CASES = [
    ('a0_full', 'A0 — Đầy đủ'),
    ('a1_no_reg', 'A1 — Bỏ regularization'),
    ('a2_no_cov', 'A2 — Bỏ decorrelation'),
    ('a3_no_cue_margin', 'A3 — Bỏ cue-margin'),
    ('a4_no_separation', 'A4 — Bỏ separation'),
    ('b1_no_inv', 'B1 — Bỏ invariance'),
    ('b2_no_var', 'B2 — Bỏ variance'),
]
METRICS = ['APCER', 'BPCER', 'ACER', 'AUC']


def percent(value):
    return f'{100 * value:.2f}%'.replace('.', ',')


def export(output, report_date):
    base_path = ROOT / 'results/base_safe/test_metrics.json'
    base = read_json(base_path)
    runs = []
    for case, label in CASES:
        folder = ROOT / 'results/ablations' / f'{case}_s42'
        report = read_json(folder / 'test_metrics.json')
        calibration_path = folder / 'calibration.json'
        calibration = read_json(calibration_path)
        if report.get('completed_schedule') is not True:
            raise ValueError(f'Incomplete run: {case}')
        if report['test_manifest_sha256'] != base['test_manifest_sha256']:
            raise ValueError(f'Test manifest differs: {case}')
        if report['calibration_sha256'] != file_digest(calibration_path):
            raise ValueError(f'Calibration changed: {case}')
        if calibration['checkpoint_sha256'] != report['checkpoint_sha256']:
            raise ValueError(f'Checkpoint provenance differs: {case}')
        if calibration['alpha'] != .01 or calibration['calibration_samples'] != 722:
            raise ValueError(f'Calibration protocol differs: {case}')
        runs.append((case, label, report['metrics']))
    if file_digest(ROOT / 'splits/cue/test.csv') != base['test_manifest_sha256']:
        raise ValueError('Fixed test manifest changed')
    for metrics in [base['metrics']] + [item[2] for item in runs]:
        if metrics['samples'] != 2376 or metrics['TN'] + metrics['FP'] != 1093 or metrics['TP'] + metrics['FN'] != 1283:
            raise ValueError('Test class counts differ')
        expected = [metrics['FN'] / 1283, metrics['FP'] / 1093]
        if not all(math.isclose(metrics[key], value) for key, value in zip(METRICS[:2], expected)):
            raise ValueError('Confusion counts and rates differ')
        if not math.isclose(metrics['ACER'], sum(expected) / 2):
            raise ValueError('ACER differs from APCER/BPCER')

    doc = Document()
    section = doc.sections[0]
    section.page_width, section.page_height = Cm(21), Cm(29.7)
    section.left_margin = section.right_margin = Cm(1.7)
    section.top_margin = section.bottom_margin = Cm(1.5)
    normal = doc.styles['Normal']
    normal.font.name, normal.font.size = 'Arial', Pt(10)
    normal.paragraph_format.space_after = Pt(5)
    normal.paragraph_format.line_spacing = 1.05
    for name, size in [('Title', 16), ('Heading 1', 12)]:
        style = doc.styles[name]
        style.font.name, style.font.size = 'Arial', Pt(size)
        style.font.color.rgb = RGBColor.from_string('183B56')
    doc.core_properties.title = 'Báo cáo kết quả Base, Dev và Ablation cue-JEPA'
    doc.core_properties.author = 'TrongTV'
    doc.core_properties.subject = 'Kết quả đã đo trên dataset_15_12_2022, seed 42'
    doc.add_heading('BÁO CÁO KẾT QUẢ THỰC NGHIỆM', 0)
    doc.add_paragraph(f'Ngày {report_date.strftime("%d/%m/%Y")}  |  Dataset: dataset_15_12_2022  |  Seed: 42')
    doc.add_paragraph('Tập test cố định: 2.376 ảnh (1.093 live, 1.283 spoof). '
                      'APCER, BPCER, ACER càng thấp càng tốt; AUC càng cao càng tốt.')
    headers = ['Phương pháp / cấu hình', 'APCER ↓', 'BPCER ↓', 'ACER ↓', 'AUC ↑']
    widths = [7.2, 2.6, 2.6, 2.6, 2.6]
    full = runs[0][2]
    doc.add_heading('1. So sánh Base và Dev', level=1)
    add_table(doc, headers, [
        ['Base CLIP'] + [percent(base['metrics'][key]) for key in METRICS],
        ['Dev cue-JEPA đầy đủ (A0)'] + [percent(full[key]) for key in METRICS],
    ], widths, highlight={(1, column) for column in range(1, 5)})
    difference = (base['metrics']['ACER'] - full['ACER']) * 100
    doc.add_paragraph(f'Dev tốt hơn trên cả 4 chỉ số; ACER giảm {difference:.2f} điểm phần trăm.'.replace(f'{difference:.2f}', f'{difference:.2f}'.replace('.', ',')))
    doc.add_paragraph('Base train live-only, chọn best checkpoint và ngưỡng Youden bằng validation có spoof. '
                      'Dev train live + spoof, dùng last checkpoint sau 50 epoch và phân vị 99% từ 722 live calibration. '
                      'Đây là so sánh toàn hệ thống; chưa tách riêng đóng góp kiến trúc.')
    doc.add_heading('2. Kết quả Ablation', level=1)
    values = [[label] + [percent(metrics[key]) for key in METRICS] for _, label, metrics in runs]
    best = {}
    for column, key in enumerate(METRICS, start=1):
        optimum = (max if key == 'AUC' else min)(metrics[key] for _, _, metrics in runs)
        best.update({(index, column): True for index, (_, _, metrics) in enumerate(runs) if metrics[key] == optimum})
    add_table(doc, headers, values, widths, highlight=best)
    comments = [
        'Bỏ cue-margin và separation làm ACER tăng lần lượt 3,68 và 7,87 điểm phần trăm so với A0.',
        'Bỏ variance hoặc toàn bộ regularization làm ACER tăng; decorrelation và invariance chưa cho thấy lợi ích rõ ở seed này.',
        'B1 có ACER thấp nhất (6,33%); A4 có AUC cao nhất (97,89%) nhưng ACER cao nhất (14,36%). AUC tốt chưa bảo đảm lỗi thấp tại ngưỡng đang dùng.',
        'Mới có một seed; cần seed 43 và 44 để xác nhận. B3–B6 chưa có kết quả trong báo cáo.',
    ]
    for comment in comments:
        doc.add_paragraph(comment, style='List Bullet')
    source = doc.add_paragraph('Nguồn: results/base_safe/test_metrics.json; results/ablations/{a0_full, '
                               'a1_no_reg, a2_no_cov, a3_no_cue_margin, a4_no_separation, b1_no_inv, b2_no_var}_s42/test_metrics.json. '
                               'Dev trong báo cáo là run A0 mới, không phải run dev cũ có ACER 11,49%.')
    for run in source.runs:
        run.font.size = Pt(8)
        run.font.color.rgb = RGBColor.from_string('52616B')
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    footer.add_run('SLIP  •  Trang ')
    field = OxmlElement('w:fldSimple')
    field.set(qn('w:instr'), 'PAGE')
    footer._p.append(field)
    output.parent.mkdir(parents=True, exist_ok=True)
    doc.save(output)
    check = Document(output)
    if len(check.tables) != 2 or [len(table.rows) for table in check.tables] != [3, 8]:
        raise ValueError('Exported report table structure differs')
    expected_text = [cell.text for table in doc.tables for row in table.rows for cell in row.cells]
    actual_text = [cell.text for table in check.tables for row in table.rows for cell in row.cells]
    if expected_text != actual_text:
        raise ValueError('Exported table values differ')
    print(f'Saved {output} ({output.stat().st_size:,} bytes); verified 2 tables and all metric values.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--date', type=date.fromisoformat, default=date(2026, 12, 3))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    export(args.output or ROOT / 'reports' / f'bao_cao_base_dev_ablation_{args.date.isoformat()}.docx', args.date)
