# SQL 查詢

資料庫：`結果/紀錄.sqlite`。表：images、quality、eval_image、eval_object、signals、prediction（各含 model 欄）。

## 各光線類型的失敗率（YOLOv8s）

```sql
SELECT i.light, COUNT(*) AS n, ROUND(AVG(e.fail), 3) AS fail_rate, ROUND(AVG(e.n_gt), 2) AS mean_objects
FROM eval_image e JOIN images i USING (image)
WHERE e.model = 'yolov8s'
GROUP BY i.light ORDER BY fail_rate DESC;
```

| light    |    n |   fail_rate |   mean_objects |
|:---------|-----:|------------:|---------------:|
| Screen   |  165 |       0.709 |           3.22 |
| Weak     |  705 |       0.614 |           4.1  |
| Strong   | 2057 |       0.587 |           4.21 |
| Low      |  241 |       0.577 |           1.56 |
| Window   |  362 |       0.572 |           3.22 |
| Shadow   |   56 |       0.554 |           2.96 |
| Object   |  498 |       0.54  |           4.17 |
| Single   |  761 |       0.535 |           2.65 |
| Twilight |  415 |       0.455 |           2.62 |
| Ambient  | 2094 |       0.422 |           2.25 |

## 兩個模型都失敗、都成功、只有一個失敗的影像數

```sql
SELECT s.fail AS v8s_fail, m.fail AS v8m_fail, COUNT(*) AS n
FROM eval_image s JOIN eval_image m ON s.image = m.image AND s.model = 'yolov8s' AND m.model = 'yolov8m'
GROUP BY s.fail, m.fail;
```

|   v8s_fail |   v8m_fail |    n |
|-----------:|-----------:|-----:|
|          0 |          0 | 3245 |
|          0 |          1 |  226 |
|          1 |          0 |  703 |
|          1 |          1 | 3180 |

## 最小 20% 物體的召回率，依室內外（YOLOv8s）

```sql
WITH o AS (
  SELECT eo.*, i.inout, NTILE(5) OVER (ORDER BY eo.rel_area) AS size_q
  FROM eval_object eo JOIN images i USING (image) WHERE eo.model = 'yolov8s')
SELECT inout, COUNT(*) AS n, ROUND(AVG(detected), 3) AS recall FROM o WHERE size_q = 1 GROUP BY inout;
```

| inout   |    n |   recall |
|:--------|-----:|---------:|
| indoor  | 1082 |    0.369 |
| outdoor | 3656 |    0.472 |

## 測試集：預測失敗機率最高 10% 的實際失敗率（YOLOv8s）

```sql
WITH t AS (SELECT p_fail, fail, NTILE(10) OVER (ORDER BY p_fail DESC) AS dec
           FROM prediction WHERE model = 'yolov8s' AND split = 'test')
SELECT dec AS decile, COUNT(*) AS n, ROUND(AVG(p_fail), 3) AS mean_pred, ROUND(AVG(fail), 3) AS actual
FROM t GROUP BY dec ORDER BY dec;
```

|   decile |   n |   mean_pred |   actual |
|---------:|----:|------------:|---------:|
|        1 | 256 |       0.931 |    0.98  |
|        2 | 256 |       0.857 |    0.863 |
|        3 | 256 |       0.731 |    0.691 |
|        4 | 256 |       0.627 |    0.605 |
|        5 | 256 |       0.528 |    0.48  |
|        6 | 256 |       0.43  |    0.402 |
|        7 | 256 |       0.343 |    0.34  |
|        8 | 256 |       0.268 |    0.227 |
|        9 | 255 |       0.205 |    0.176 |
|       10 | 255 |       0.16  |    0.102 |
