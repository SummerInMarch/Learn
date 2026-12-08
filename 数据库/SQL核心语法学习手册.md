# SQL 核心语法学习手册

## SQL 和 MySQL

SQL 是操作关系数据库的语言；MySQL 是使用 SQL 的数据库管理系统。Oracle、PostgreSQL 等也使用 SQL，但在数据类型、分页、事务设置和部分语法上有差异。本手册以常见 SQL 为主，实验使用的数据库产品尚待确认。

示例表：

- `student(student_id, name, major)`：学生的学号、姓名、专业。
- `course(course_id, course_name, credit)`：课程号、课程名、学分。
- `enrollment(student_id, course_id, score)`：选课学生、课程与成绩。

## 1. 查询与筛选

```sql
-- 查询学生学号和姓名
SELECT student_id, name FROM student;
-- 查询所有列
SELECT * FROM student;
-- 不重复的专业
SELECT DISTINCT major FROM student;
-- 筛选计算机专业的学生
SELECT student_id, name FROM student WHERE major = '计算机';
```

`SELECT` 指定结果列，`FROM` 指定数据来源，`WHERE` 筛选行。`DISTINCT` 对所选列的整个组合去重。

| 条件 | 含义 | 示例 |
|---|---|---|
| `=`, `<>`, `>`, `<`, `>=`, `<=` | 比较 | `score >= 60` |
| `AND`, `OR`, `NOT` | 逻辑组合 | `score >= 60 AND score < 90` |
| `IN` | 属于集合 | `major IN ('数学', '计算机')` |
| `BETWEEN ... AND ...` | 范围，包含两端 | `score BETWEEN 60 AND 89` |
| `LIKE` | 模糊匹配 | `name LIKE '王%'` |
| `IS NULL`, `IS NOT NULL` | 空值判断 | `score IS NULL` |

`LIKE` 中 `%` 匹配零个或多个字符，`_` 匹配一个字符。字符串用单引号。空值用 `IS NULL` 判断，不用 `= NULL`。混用 `AND` 和 `OR` 时使用括号明确条件。

```sql
-- 姓王且专业为数学或计算机
SELECT name FROM student
WHERE name LIKE '王%' AND (major = '数学' OR major = '计算机');
```

## 2. 排序

```sql
-- 成绩从高到低，同分按学号升序
SELECT student_id, score FROM enrollment
ORDER BY score DESC, student_id ASC;
```

`ASC` 为升序（默认），`DESC` 为降序。没有 `ORDER BY` 时，不应假定结果顺序。限制返回行数的写法因数据库而异，例如 MySQL 常用 `LIMIT`。

## 3. 聚合与分组

| 函数 | 含义 |
|---|---|
| `COUNT(*)` | 统计行数 |
| `COUNT(score)` | 统计成绩非空的行数 |
| `SUM(score)` | 求和 |
| `AVG(score)` | 平均值 |
| `MAX(score)` / `MIN(score)` | 最大值 / 最小值 |

除 `COUNT(*)` 外，上述聚合函数通常忽略对应列的 `NULL`。`AS` 可以为结果列设置别名。

```sql
-- 按课程统计人数
SELECT course_id, COUNT(*) AS student_count
FROM enrollment
GROUP BY course_id;

-- 仅保留有至少两条选课记录的课程
SELECT course_id, COUNT(*) AS student_count
FROM enrollment
GROUP BY course_id
HAVING COUNT(*) >= 2;

-- 先筛选非空成绩，再筛选平均分达到 80 的课程
SELECT course_id, AVG(score) AS avg_score
FROM enrollment
WHERE score IS NOT NULL
GROUP BY course_id
HAVING AVG(score) >= 80;
```

`WHERE` 筛选分组前的行；`HAVING` 筛选分组后的组。分组查询中，`SELECT` 中的普通列通常应包含在 `GROUP BY` 中。

## 4. 连接查询

```sql
-- 查询学生姓名和课程名称
SELECT s.name, c.course_name
FROM student AS s
JOIN enrollment AS e ON s.student_id = e.student_id
JOIN course AS c ON e.course_id = c.course_id;
```

`s`、`e`、`c` 是表别名，`ON` 指定匹配条件。`JOIN` 默认为内连接，只保留满足条件的匹配结果。

```sql
-- 保留所有学生，包括没有选课的人
SELECT s.name, e.course_id
FROM student AS s
LEFT JOIN enrollment AS e ON s.student_id = e.student_id;
```

`LEFT JOIN` 保留左表全部行；右表无匹配时，右表结果列为 `NULL`。如果在 `WHERE` 中要求右表的某列满足条件，可能把未匹配的行过滤掉。

## 5. 子查询与集合

```sql
-- 查询选了 C01 的学生姓名
SELECT name FROM student
WHERE student_id IN (
    SELECT student_id FROM enrollment WHERE course_id = 'C01'
);

-- 查询至少选过一门课的学生
SELECT s.student_id, s.name
FROM student AS s
WHERE EXISTS (
    SELECT 1 FROM enrollment AS e
    WHERE e.student_id = s.student_id
);
```

`IN` 判断值是否在子查询结果中；`EXISTS` 判断子查询是否有行；`NOT EXISTS` 判断是否没有行。

```sql
-- 选了 C01 或 C02 的学生，结果去重
SELECT student_id FROM enrollment WHERE course_id = 'C01'
UNION
SELECT student_id FROM enrollment WHERE course_id = 'C02';
```

`UNION` 合并结果并去重；`UNION ALL` 不去重。两侧查询的列数须一致，对应列类型应兼容。

## 6. 插入、修改和删除

```sql
INSERT INTO student (student_id, name, major)
VALUES ('S04', '小赵', '数学');

UPDATE student
SET name = '赵明', major = '计算机'
WHERE student_id = 'S04';

DELETE FROM student WHERE student_id = 'S04';
```

`INSERT` 插入行，列名与值依次对应；`UPDATE` 修改行；`DELETE` 删除行。**UPDATE 和 DELETE 不写 WHERE 时，会作用于表中的所有行。**操作还可能受到主键和外键等约束影响。

## 7. 建表和约束

```sql
CREATE TABLE student (
    student_id VARCHAR(20) PRIMARY KEY,
    name       VARCHAR(50) NOT NULL,
    major      VARCHAR(50)
);
```

| 关键词 | 作用 |
|---|---|
| `PRIMARY KEY` | 主键，唯一标识一行，不能为空 |
| `FOREIGN KEY` | 外键，引用另一张表中符合要求的键 |
| `NOT NULL` | 列不允许为空 |
| `UNIQUE` | 要求列或列组合满足唯一性 |
| `CHECK` | 要求数据满足条件 |
| `DEFAULT` | 未提供值时使用默认值 |

```sql
-- 假设 student 和 course 表及其被引用的键已存在
CREATE TABLE enrollment (
    student_id VARCHAR(20),
    course_id  VARCHAR(20),
    score      DECIMAL(5, 2),
    PRIMARY KEY (student_id, course_id),
    FOREIGN KEY (student_id) REFERENCES student(student_id),
    FOREIGN KEY (course_id) REFERENCES course(course_id),
    CHECK (score >= 0 AND score <= 100)
);
```

主键防止重复的学号和课程号组合；外键检查所引用的学生和课程是否存在。不同数据库对数据类型、约束及 `UNIQUE` 与 `NULL` 的具体处理可能不同。

```sql
-- 给学生表添加一列
ALTER TABLE student ADD email VARCHAR(100);
-- 删除选课表及其结构
DROP TABLE enrollment;
```

`DELETE` 删除行；`DROP TABLE` 删除整张表及其结构。建表和修改表结构的语法可能因产品而异。

## 8. 事务

`COMMIT` 提交事务；`ROLLBACK` 撤销尚未提交的事务。普通 `ROLLBACK` 不能撤销已经提交的事务。事务如何开始、是否自动提交，取决于数据库及连接设置。

## 9. 常见查询书写顺序

```sql
SELECT 列或聚合结果
FROM 表
JOIN 另一张表 ON 连接条件
WHERE 行筛选条件
GROUP BY 分组列
HAVING 分组筛选条件
ORDER BY 排序列;
```

记住：`WHERE` 筛选行，`GROUP BY` 分组，`HAVING` 筛选组，`ORDER BY` 排序。并非每条查询都需要全部子句。

## 学习建议

先读懂示例，尤其是 `WHERE`、分组、连接和子查询。读完后通过题目检查，不需要一次背下所有语法；具体数据库和考试范围确认后再补充对应方言。
