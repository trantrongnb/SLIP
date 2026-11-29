"""Export a source-checked CSV and DOCX comparison of base CLIP and cue-JEPA.

Requires python-docx. Reads existing artifacts only; never trains or tests models.
"""

import argparse
import csv
import hashlib
import json
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / 'reports'


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def read_counts(path):
    with path.open(newline='', encoding='utf-8-sig') as stream:
        rows = list(csv.DictReader(stream))
    if not rows or any(row['label'] not in {'0', '1'} for row in rows):
        raise ValueError(f'Invalid manifest: {path}')
    return Counter(int(row['label']) for row in rows)


def verified_data():
    base = read_json(ROOT / 'results/base_safe/test_metrics.json')
    cue = read_json(ROOT / 'results/dev_cue_jepa/test_metrics.json')
    base_run = read_json(ROOT / 'checkpoints/base_safe/run.json')
    cue_run = read_json(ROOT / 'checkpoints/dev_cue_jepa/run.json')
    calibration = read_json(ROOT / 'results/dev_cue_jepa/calibration.json')
    base_history = read_json(ROOT / 'checkpoints/base_safe/validation_history.json')
    cue_history = read_json(ROOT / 'checkpoints/dev_cue_jepa/history.json')
    base_manifest = ROOT / 'splits/test.csv'
    cue_manifest = ROOT / 'splits/cue/test.csv'
    base_hash, cue_hash = file_digest(base_manifest), file_digest(cue_manifest)
    if not base_hash == cue_hash == base['test_manifest_sha256'] == cue['test_manifest_sha256']:
        raise ValueError('Base and cue-JEPA must use the same fixed test manifest')
    counts = read_counts(base_manifest)
    if counts != read_counts(cue_manifest):
        raise ValueError('Test class counts differ')
    if len(base_history) != 50 or base_history[-1]['epoch'] != 50:
        raise ValueError('Base training is not recorded through epoch 50')
    if len(cue_history) != 50 or cue_history[-1]['epoch'] != 50 or not cue.get('completed_schedule'):
        raise ValueError('Cue-JEPA training is not recorded through epoch 50')
    best_epochs = [item['epoch'] for item in base_history if item.get('updated_best')]
    if not best_epochs:
        raise ValueError('Base selected checkpoint epoch is missing')
    if Path(base['checkpoint']).name != 'best.pth' or Path(calibration['checkpoint']).name != 'last.pth':
        raise ValueError('Unexpected checkpoint selection')
    if base['checkpoint_sha256'] != file_digest(base['checkpoint']):
        raise ValueError('Base checkpoint changed since its test')
    if cue['checkpoint_sha256'] != calibration['checkpoint_sha256'] or cue['checkpoint_sha256'] != file_digest(calibration['checkpoint']):
        raise ValueError('Cue-JEPA checkpoint changed since its test')
    if cue['calibration_sha256'] != file_digest(ROOT / 'results/dev_cue_jepa/calibration.json'):
        raise ValueError('Cue-JEPA calibration changed since its test')
    if calibration['protocol_sha256']['test'] != cue_hash or not calibration['completed_schedule']:
        raise ValueError('Cue-JEPA calibration provenance differs')
    if cue_run['training']['planned_epochs'] != 50 or base_run['args']['epochs'] != 50:
        raise ValueError('Unexpected planned training schedule')

    for name, report in [('base', base), ('cue-JEPA', cue)]:
        m = report['metrics']
        if m['TN'] + m['FP'] != counts[0] or m['TP'] + m['FN'] != counts[1]:
            raise ValueError(f'{name}: confusion counts differ from test manifest')
        if abs(m['APCER'] - m['FN'] / counts[1]) > 1e-12 or abs(m['BPCER'] - m['FP'] / counts[0]) > 1e-12:
            raise ValueError(f'{name}: rates differ from confusion counts')
        if abs(m['ACER'] - (m['APCER'] + m['BPCER']) / 2) > 1e-12:
            raise ValueError(f'{name}: ACER differs from APCER/BPCER')

    base_train = read_counts(ROOT / 'splits/train.csv')
    cue_train = read_counts(ROOT / 'splits/cue/train.csv')
    if base_train[0] != base_run['training_live_frames'] or base_train[1] != 0:
        raise ValueError('Base training counts changed')
    if cue_train[0] != cue_run['training']['cue_counts']['live'] or cue_train[1] != sum(
            count for name, count in cue_run['training']['cue_counts'].items() if name != 'live'):
        raise ValueError('Cue-JEPA training counts changed')
    if read_counts(ROOT / 'splits/cue/calibration_live.csv')[0] != calibration['calibration_samples']:
        raise ValueError('Cue-JEPA live calibration count changed')
    return dict(base=base, cue=cue, base_run=base_run, cue_run=cue_run,
                calibration=calibration, base_best_epoch=best_epochs[-1],
                test_counts=counts, base_train=base_train, cue_train=cue_train,
                test_sha256=base_hash)


def rows(data):
    mapping = [
        ('base_safe', 'Base CLIP', data['base'], data['base_train'], data['base_best_epoch'],
         'Youden trên validation live + spoof', 'best.pth'),
        ('dev_cue_jepa', 'Dev cue-JEPA', data['cue'], data['cue_train'], 50,
         'Phân vị 99% từ 722 live calibration', 'last.pth'),
    ]
    output = []
    for run, method, report, train_counts, selected_epoch, policy, checkpoint in mapping:
        m = report['metrics']
        output.append(dict(
            run_id=run, phuong_phap=method, trang_thai='Hoàn tất 50 epoch; đã test',
            train_live=train_counts[0], train_spoof=train_counts[1],
            test_live=data['test_counts'][0], test_spoof=data['test_counts'][1],
            APCER_pct=round(100 * m['APCER'], 4), BPCER_pct=round(100 * m['BPCER'], 4),
            ACER_pct=round(100 * m['ACER'], 4), AUC_pct=round(100 * m['AUC'], 4),
            TP_spoof_dung=m['TP'], FN_spoof_bo_sot=m['FN'],
            FP_live_bao_nham=m['FP'], TN_live_dung=m['TN'],
            nguong=round(m['threshold'], 10), cach_chon_nguong=policy,
            checkpoint=checkpoint, epoch_checkpoint=selected_epoch,
            test_manifest_sha256=data['test_sha256'],
            nguon_metrics=f'results/{run}/test_metrics.json',
            ghi_chu=('Base chỉ train live; dùng spoof validation để chọn checkpoint/ngưỡng.' if run == 'base_safe'
                     else 'Train live + spoof; cue loại tấn công từ metadata phụ; live-only calibration.'),
        ))
    difference = {key: '' for key in output[0]}
    difference.update(run_id='delta_dev_minus_base', phuong_phap='Chênh lệch: dev − base',
                      trang_thai='So sánh trên cùng tập test',
                      ghi_chu='Đơn vị APCER/BPCER/ACER/AUC: điểm phần trăm; số ảnh: dev trừ base.')
    for name in ['APCER_pct', 'BPCER_pct', 'ACER_pct', 'AUC_pct']:
        difference[name] = round(output[1][name] - output[0][name], 4)
    for name in ['TP_spoof_dung', 'FN_spoof_bo_sot', 'FP_live_bao_nham', 'TN_live_dung']:
        difference[name] = output[1][name] - output[0][name]
    return output + [difference]


def export_csv(path, report_rows):
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(report_rows[0]))
        writer.writeheader()
        writer.writerows(report_rows)
    with path.open(newline='', encoding='utf-8-sig') as stream:
        check = list(csv.DictReader(stream))
    if len(check) != 3 or check[-1]['run_id'] != 'delta_dev_minus_base':
        raise ValueError('CSV verification failed')


def shade(cell, fill):
    node = OxmlElement('w:shd')
    node.set(qn('w:fill'), fill)
    cell._tc.get_or_add_tcPr().append(node)


def add_table(doc, headers, values, widths, highlight=None):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = 'Table Grid'
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    for cell, title in zip(table.rows[0].cells, headers):
        cell.text = title
        shade(cell, '183B56')
        for run in cell.paragraphs[0].runs:
            run.bold = True
            run.font.color.rgb = RGBColor(255, 255, 255)
    for index, values_row in enumerate(values):
        cells = table.add_row().cells
        for column, (cell, value) in enumerate(zip(cells, values_row)):
            cell.text = str(value)
            if index % 2 == 0:
                shade(cell, 'F1F5F9')
            if highlight and (index, column) in highlight:
                shade(cell, 'DDF0E5')
                for run in cell.paragraphs[0].runs:
                    run.bold = True
    for row in table.rows:
        row._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
        for cell, width in zip(row.cells, widths):
            cell.width = Cm(width)
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            for paragraph in cell.paragraphs:
                paragraph.paragraph_format.space_after = Pt(4)
                paragraph.paragraph_format.space_before = Pt(4)
                for run in paragraph.runs:
                    run.font.size = Pt(9)
    doc.add_paragraph().paragraph_format.space_after = Pt(0)


def export_docx(path, report_rows, data, report_date):
    doc = Document()
    section = doc.sections[0]
    section.page_width, section.page_height = Cm(21), Cm(29.7)
    section.top_margin, section.bottom_margin = Cm(1.7), Cm(1.6)
    section.left_margin = section.right_margin = Cm(1.7)
    normal = doc.styles['Normal']
    normal.font.name = 'Arial'
    normal.font.size = Pt(10)
    normal.paragraph_format.space_after = Pt(5)
    for name, size in [('Title', 18), ('Heading 1', 12)]:
        style = doc.styles[name]
        style.font.name = 'Arial'
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor.from_string('183B56')
    section.header.paragraphs[0].text = 'SLIP  |  SO SÁNH THỰC NGHIỆM'
    footer = section.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    footer.add_run(report_date.strftime('%d/%m/%Y') + '  •  Trang ')
    field = OxmlElement('w:fldSimple')
    field.set(qn('w:instr'), 'PAGE')
    footer._p.append(field)
    doc.core_properties.title = 'So sánh base CLIP và dev cue-JEPA'
    doc.core_properties.subject = 'Kết quả test face anti-spoofing trên dataset_15_12_2022'
    doc.core_properties.author = 'TrongTV'

    doc.add_heading('SO SÁNH BASE CLIP VÀ DEV CUE-JEPA', 0)
    doc.add_paragraph('Cập nhật: ' + report_date.strftime('%d/%m/%Y') +
                      '  •  Dataset: dataset_15_12_2022  •  Cùng tập test: 1.093 live + 1.283 spoof')
    doc.add_heading('Kết quả test', 1)
    base, cue, delta = report_rows
    def percent(row, name):
        return f'{row[name]:.2f}%'
    add_table(doc, ['Chỉ số', 'Base CLIP', 'Dev cue-JEPA', 'Chênh lệch'], [
        [label, percent(base, name), percent(cue, name), f'{delta[name]:+.2f} điểm %']
        for label, name in [('APCER ↓', 'APCER_pct'), ('BPCER ↓', 'BPCER_pct'),
                            ('ACER ↓', 'ACER_pct'), ('AUC ↑', 'AUC_pct')]
    ], [3.2, 3.5, 3.5, 6.2], highlight={(2, 2), (3, 2)})
    doc.add_paragraph('APCER: spoof bị nhận nhầm là live. BPCER: live bị báo nhầm là spoof. '
                      'ACER là trung bình hai tỷ lệ lỗi; AUC phản ánh khả năng xếp hạng trên mọi ngưỡng.')
    doc.add_heading('Số ảnh dự đoán đúng và sai', 1)
    add_table(doc, ['Loại kết quả', 'Base CLIP', 'Dev cue-JEPA', 'Chênh lệch'], [
        [label, base[key], cue[key], f'{delta[key]:+d}'] for label, key in [
            ('Spoof phát hiện đúng (TP)', 'TP_spoof_dung'),
            ('Spoof bỏ sót (FN)', 'FN_spoof_bo_sot'),
            ('Live báo nhầm (FP)', 'FP_live_bao_nham'),
            ('Live nhận đúng (TN)', 'TN_live_dung')]], [7.2, 3.0, 3.0, 3.2])
    doc.add_paragraph('Dev phát hiện thêm 261 spoof và giảm 107 live báo nhầm so với base trên cùng 2.376 ảnh test.')
    doc.add_heading('Điều kiện thí nghiệm', 1)
    add_table(doc, ['Nội dung', 'Base CLIP', 'Dev cue-JEPA'], [
        ['Backbone', 'CLIP ViT-B/32; fine-tune', 'Lightly DINOv3 ViT-T/16; frozen'],
        ['Training', '5.388 live; 0 spoof', '5.388 live; 5.389 spoof'],
        ['Checkpoint test', 'best.pth; epoch 23/50', 'last.pth; epoch 50/50'],
        ['Ngưỡng', 'Youden trên validation có live + spoof', 'Phân vị 99% trên 722 live calibration'],
        ['Score', 'Trung bình SCM', 'Energy cue live − attack; top-k patch'],
    ], [3.2, 6.6, 6.6])
    doc.add_paragraph('Ngưỡng test: base = 0,01828558; dev = 0,34320608. '
                      'Hai score có thang đo khác nhau nên không so trực tiếp giá trị ngưỡng. '
                      'Live calibration của dev có BPCER thực nghiệm 0,97%.')
    doc.add_heading('Nhận xét và giới hạn', 1)
    doc.add_paragraph('Trên tập test này, dev giảm ACER 15,07 điểm phần trăm và tăng AUC 18,03 điểm phần trăm. '
                      'APCER còn 22,53%, tức vẫn bỏ sót 289/1.283 ảnh spoof. Kết quả hỗ trợ việc dùng toàn bộ '
                      'quy trình cue-JEPA, nhưng chưa tách được đóng góp của kiến trúc vì dev dùng thêm spoof khi training '
                      'và quy tắc chọn ngưỡng khác base.')
    doc.add_paragraph('Cue print/replay được gán từ metadata phụ theo tên file; chưa kiểm chứng thủ công từng ảnh. '
                      'Tập test này đã được xem trong quá trình phát triển, nên cần xác nhận trên một tập độc lập '
                      'trước khi coi mức tăng là kết quả tổng quát.')
    doc.add_heading('Nguồn số liệu', 1)
    doc.add_paragraph('results/base_safe/test_metrics.json; results/dev_cue_jepa/test_metrics.json; '
                      'results/dev_cue_jepa/calibration.json; checkpoints/<run>/run.json và lịch sử training. '
                      f'Hash manifest test chung: {data["test_sha256"]}. '
                      'Đã đối chiếu checkpoint, số mẫu và confusion counts với chỉ số báo cáo.')
    doc.save(path)
    restored = Document(path)
    if len(restored.tables) != 3 or len(restored.tables[0].rows) != 5:
        raise ValueError('DOCX verification failed')
    if '11.49%' not in '\n'.join(cell.text for table in restored.tables for row in table.rows for cell in row.cells):
        raise ValueError('DOCX metrics missing')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=REPORTS)
    parser.add_argument('--date', default=datetime.now(ZoneInfo('Asia/Ho_Chi_Minh')).date().isoformat())
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    date = datetime.strptime(args.date, '%Y-%m-%d').date()
    csv_path = args.output_dir / f'comparison_base_cue_jepa_{date}.csv'
    docx_path = args.output_dir / f'comparison_base_cue_jepa_{date}.docx'
    if not args.overwrite and (csv_path.exists() or docx_path.exists()):
        raise FileExistsError('Report already exists; use --overwrite to regenerate')
    data = verified_data()
    report_rows = rows(data)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    export_csv(csv_path, report_rows)
    export_docx(docx_path, report_rows, data, date)
    print(csv_path)
    print(docx_path)


if __name__ == '__main__':
    main()
