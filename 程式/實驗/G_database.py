"""把結果存進 SQLite，並用 SQL 取分析用的資料。

輸出：結果/紀錄.sqlite、結果/SQL查詢.md
"""
import os
import sqlite3
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from lowlight.common import ROOT, TAB  # noqa: E402

sys.stdout.reconfigure(encoding='utf-8')
db = os.path.join(ROOT, '結果', '紀錄.sqlite')
if os.path.exists(db):
    os.remove(db)
con = sqlite3.connect(db)
I = pd.read_parquet(os.path.join(TAB, 'images.parquet')).drop(columns=['path'])
I.to_sql('images', con, index=False)
pd.read_parquet(os.path.join(TAB, 'quality.parquet')).to_sql('quality', con, index=False)
for m in ('yolov8s', 'yolov8m'):
    e = pd.read_parquet(os.path.join(TAB, f'img_{m}.parquet'))[['image', 'n_gt', 'n_hit', 'n_miss', 'n_fp', 'recall', 'fail']]
    e.insert(0, 'model', m)
    e.to_sql('eval_image', con, index=False, if_exists='append')
    o = pd.read_parquet(os.path.join(TAB, f'obj_{m}.parquet'))[['image', 'obj', 'cls', 'rel_area', 'detected', 'iou']]
    o.insert(0, 'model', m)
    o.to_sql('eval_object', con, index=False, if_exists='append')
    s = pd.read_parquet(os.path.join(TAB, f'signals_{m}.parquet'))
    s.insert(0, 'model', m)
    s.to_sql('signals', con, index=False, if_exists='append')
    p = pd.read_parquet(os.path.join(TAB, f'pred_{m}.parquet'))[['image', 'split', 'fail', '模型訊號|邏輯斯']]
    p = p.rename(columns={'模型訊號|邏輯斯': 'p_fail'})
    p.insert(0, 'model', m)
    p.to_sql('prediction', con, index=False, if_exists='append')
con.execute('CREATE INDEX i1 ON eval_image(model, image)')
con.execute('CREATE INDEX i2 ON eval_object(model, image)')
con.commit()

Q = {
    '各光線類型的失敗率（YOLOv8s）': """
SELECT i.light, COUNT(*) AS n, ROUND(AVG(e.fail), 3) AS fail_rate, ROUND(AVG(e.n_gt), 2) AS mean_objects
FROM eval_image e JOIN images i USING (image)
WHERE e.model = 'yolov8s'
GROUP BY i.light ORDER BY fail_rate DESC;""",
    '兩個模型都失敗、都成功、只有一個失敗的影像數': """
SELECT s.fail AS v8s_fail, m.fail AS v8m_fail, COUNT(*) AS n
FROM eval_image s JOIN eval_image m ON s.image = m.image AND s.model = 'yolov8s' AND m.model = 'yolov8m'
GROUP BY s.fail, m.fail;""",
    '最小 20% 物體的召回率，依室內外（YOLOv8s）': """
WITH o AS (
  SELECT eo.*, i.inout, NTILE(5) OVER (ORDER BY eo.rel_area) AS size_q
  FROM eval_object eo JOIN images i USING (image) WHERE eo.model = 'yolov8s')
SELECT inout, COUNT(*) AS n, ROUND(AVG(detected), 3) AS recall FROM o WHERE size_q = 1 GROUP BY inout;""",
    '測試集：預測失敗機率最高 10% 的實際失敗率（YOLOv8s）': """
WITH t AS (SELECT p_fail, fail, NTILE(10) OVER (ORDER BY p_fail DESC) AS dec
           FROM prediction WHERE model = 'yolov8s' AND split = 'test')
SELECT dec AS decile, COUNT(*) AS n, ROUND(AVG(p_fail), 3) AS mean_pred, ROUND(AVG(fail), 3) AS actual
FROM t GROUP BY dec ORDER BY dec;""",
}
md = ['# SQL 查詢', '', '資料庫：`結果/紀錄.sqlite`。表：images、quality、eval_image、eval_object、signals、prediction（各含 model 欄）。', '']
for title, sql in Q.items():
    r = pd.read_sql(sql, con)
    md += [f'## {title}', '', '```sql' + sql + '\n```', '', r.to_markdown(index=False), '']
    print(title)
    print(r.to_string(index=False))
open(os.path.join(ROOT, '結果', 'SQL查詢.md'), 'w', encoding='utf-8').write('\n'.join(md))
con.close()
