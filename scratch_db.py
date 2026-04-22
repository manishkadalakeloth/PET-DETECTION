import pymysql

conn = pymysql.connect(
    host='10.10.10.20', user='bihar_hg_support',
    password='q8P13mUPa7wdGVVkkHK55VR6RhYSWObxwUg',
    db='bihar_homeguards_pet_apr_2026', port=3306, charset='utf8mb4'
)
cursor = conn.cursor()

venue_name = "B.S.A.P-19, Near- Barauni Refinery Township, Begusarai, Pin Code - 851117"

query = """
SELECT status, result, update_status, COUNT(*)
FROM results r
WHERE r.petshift = 'Group B'
  AND r.petdate = '13-04-2026'
  AND r.petlocation = %s
  AND r.bib IS NOT NULL
GROUP BY status, result, update_status
"""
cursor.execute(query, (venue_name,))
rows = cursor.fetchall()
print("Group B Breakdown by status:")
for row in rows:
    print(row)

conn.close()
