# DADS7201 Network Analysis Dashboard — HW1 + HW2

Streamlit app รวม 2 งานในหน้าเดียวแบบ Tabs

## Tabs

1. **HW1 SET50**
   - สร้าง Social Network ของบริษัท SET50 กับผู้ถือหุ้นใหญ่ 5 อันดับแรก
   - ดึงข้อมูลผู้ถือหุ้นจริงจาก SET ตอนรันแอป
   - ใช้ `% การถือหุ้น` เป็นน้ำหนักเส้น

2. **HW2 Memetracker**
   - อ่าน Memetracker dataset แบบ streaming ไม่โหลดไฟล์ใหญ่ทั้งหมดเข้า RAM
   - สร้าง domain hyperlink graph
   - Import เข้า Neo4j
   - คำนวณ centrality และ Louvain ด้วย Cypher/Neo4j GDS
   - แสดงกราฟแบบไล่สีพร้อม legend และคำอธิบาย

## วิธีรัน

```powershell
py -m pip install -r requirements.txt
py -m streamlit run app.py
```

## Neo4j GDS สำหรับ HW2

ถ้ายังไม่มี Neo4j GDS container:

```powershell
docker rm -f neo4j-gds
@"
NEO4J_AUTH=neo4j/12345678
NEO4J_PLUGINS=["graph-data-science"]
"@ | Set-Content -Encoding ascii neo4j.env

docker run -d --name neo4j-gds -p 7474:7474 -p 7687:7687 --env-file neo4j.env neo4j:5
```

เช็ก GDS ใน Neo4j Browser:

```cypher
RETURN gds.version();
```

## Deploy note

- HW1 ใช้ Streamlit Cloud ได้ตามปกติ ถ้า SET endpoint ตอบกลับได้
- HW2 ถ้า Deploy บน Streamlit Cloud จะใช้ `bolt://localhost:7687` ไม่ได้ ต้องใช้ Neo4j ที่ออนไลน์ได้ เช่น Aura/remote server
- ถ้ารัน local ใช้ `bolt://localhost:7687` ได้
