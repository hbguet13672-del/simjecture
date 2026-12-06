"""Bounded new public-API recovery path; no inference from access failure.
Trace: director_9806d917c54fd1c1806acd54, revised advice 76912abeb801470683851a03b6d2e6dd.
"""
import json,time,hashlib,urllib.request,urllib.error
from pathlib import Path
from datetime import datetime,timezone
out=Path('figshare_recovery');out.mkdir(exist_ok=True)
records=[]
def get(label,url):
 r={'label':label,'url':url,'utc':datetime.now(timezone.utc).isoformat()};t=time.monotonic()
 try:
  req=urllib.request.Request(url,headers={'User-Agent':'Xpinch scientific data verification/1.0','Accept':'application/json'})
  with urllib.request.urlopen(req,timeout=18) as f:
   body=f.read(4*1024*1024);r.update(status=f.status,final_url=f.url,headers=dict(f.headers))
 except urllib.error.HTTPError as e:
  body=e.read(1024*1024);r.update(status=e.code,error=str(e),headers=dict(e.headers))
 except Exception as e:body=b'';r.update(status=None,error=repr(e))
 r['seconds']=time.monotonic()-t;r['bytes']=len(body);r['sha256']=hashlib.sha256(body).hexdigest()
 dest=out/(label+'.body');dest.write_bytes(body);r['path']=str(dest);records.append(r)
 try:return json.loads(body)
 except Exception:return None
article=get('article','https://api.figshare.com/v2/articles/30860120')
versions=get('versions','https://api.figshare.com/v2/articles/30860120/versions')
files=[]
if isinstance(article,dict):
 files=article.get('files',[])
 for i,f in enumerate(files[:8]):
  if f.get('size',999999999)<=2*1024*1024 and f.get('download_url'):get('file_'+str(i),f['download_url'])
r={'advice_ref':'76912abeb801470683851a03b6d2e6dd','director_ref':'director_9806d917c54fd1c1806acd54','doi':'10.6084/m9.figshare.30860120','recovery_change':'public Figshare article/version API replacing previously blocked APS supplemental path','records':records,'article_available':isinstance(article,dict) and 'id' in article,'versions_available':isinstance(versions,list),'files':files,'local_field_constraints':'unknown until actual content examined; HTTP failure is not absence','new_simulation':False}
Path('figshare_access.json').write_text(json.dumps(r,ensure_ascii=False,indent=2))
print(json.dumps({k:v for k,v in r.items() if k not in ['records','files']}))
