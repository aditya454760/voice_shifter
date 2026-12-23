"""Optional localhost-only listening panel. No model or file management endpoints."""
import os,re,secrets,sys
from pathlib import Path
from fastapi import FastAPI,HTTPException
from fastapi.responses import FileResponse
import uvicorn
from lab import checked,read
app=FastAPI(openapi_url=None,docs_url=None,redoc_url=None)
token=secrets.token_urlsafe(24)

@app.get("/{ticket}/{asset}")
def serve(ticket:str,asset:str):
    if ticket!=token or not re.fullmatch(r"(index\.html|[0-9a-f]{12}\.wav)",asset):
        raise HTTPException(404)
    d=base/"run45"
    checked(base,d)
    path=d/"listen"/asset
    if not path.is_file() or path.is_symlink(): raise HTTPException(404)
    return FileResponse(path,headers={"Cache-Control":"no-store","Referrer-Policy":"no-referrer"})

if __name__=="__main__":
    base=Path(sys.argv[1]).resolve()
    print(f"http://127.0.0.1:8787/{token}/index.html",flush=True)
    uvicorn.run(app,host="127.0.0.1",port=8787,access_log=False)
