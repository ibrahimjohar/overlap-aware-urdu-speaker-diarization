from common import db

con = db()
q = """SELECT CASE WHEN c.title LIKE '%Tamasha%' THEN 'Tamasha' ELSE 'Other' END grp,
 COUNT(*), SUM(d.duration_s)/3600,
 SUM(CASE WHEN s.video_id IS NOT NULL THEN d.duration_s END)/3600,
 SUM(d.duration_s*s.overlap_ratio)/3600
 FROM downloads d JOIN videos v USING(video_id) JOIN channels c USING(channel_id)
 LEFT JOIN screening s ON s.video_id=d.video_id AND s.stage='full'
 WHERE d.status='ok' GROUP BY grp"""
print("group | videos | hours | full-screened h | overlap h")
for r in con.execute(q):
    print(" | ".join(f"{x:.1f}" if isinstance(x, float) else str(x) for x in r))
