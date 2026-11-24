"""Consulta solo metadatos de estacion: no descarga ondas, catalogo ni etiquetas de test."""
import csv,io,json,urllib.parse,urllib.request,urllib.error
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]

if __name__=='__main__':
    params={'net':'CI','sta':'GSC','cha':'BH?','level':'channel','starttime':'2025-01-01T00:00:00',
            'endtime':'2025-02-01T00:00:00','format':'text','nodata':'404'}
    url='https://service.scedc.caltech.edu/fdsnws/station/1/query?'+urllib.parse.urlencode(params)
    try:
        with urllib.request.urlopen(url,timeout=45) as response:body=response.read(1_000_001).decode('utf-8')
    except urllib.error.HTTPError as exc:
        detail=exc.read(5000).decode('utf-8',errors='replace')
        print(detail)
        raise SystemExit('Consulta de metadatos rechazada: HTTP '+str(exc.code))
    if len(body)>1_000_000:raise ValueError('Metadatos excesivos')
    records=list(csv.DictReader(io.StringIO(body.lstrip('#')),delimiter='|'))
    output=Path(__file__).resolve().parents[1]/'artefactos'
    (output/'metadatos_reserva_202501.txt').write_text(body,encoding='utf-8')
    summary={'queried_station_metadata_only':True,'source_url':url,'start':'2025-01-01','end_exclusive':'2025-02-01',
        'channels':records,'waveforms_downloaded':False,'catalog_downloaded':False,'targets_examined':False,
        'scientific_test_evaluated':False,
        'limitations':'Channel metadata does not establish waveform continuity or catalog completeness; no final evaluation protocol frozen.'}
    (output/'reserva_202501.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary,indent=2))
