"""Datos sinteticos solo para pruebas: fuga temporal, lotes, metricas y reanudacion."""
import contextlib
import copy
import io
import sys
import tempfile
import shutil
import unittest
from pathlib import Path
from unittest.mock import patch

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE / 'src'))
import numpy as np
import pandas as pd
import requests
import torch
from comun import ROOT, write_json, read_json, sha256, relative
from protocolo import select_block, validate_protocol, nonoverlap_positions, spread_subset, time_ns
from almacen import make_loader, training_statistics
from ajuste import seed_all, model_for, fit_stage, cpu_state, predict
from evaluacion import metrics, paired_block_comparison
from adquisicion import ArchiveDownloader
from experimento import freeze_run, run_development, evaluate_test

class FakeStore:
    def __init__(self):
        self.x = np.random.default_rng(5).normal(size=(12,3,2400)).astype(np.float32)
    def get(self,index):
        return self.x[index]
    def batch(self,indices):
        return self.x[indices]

def model_config():
    return {'target_rate_hz':100,'lstm_hidden_size':4,'model':{'dim':8,'heads':2,'layers':1,
        'feedforward':16,'dropout':0.,'conv_kernels':[10,5,2],'conv_strides':[10,5,2],
        'position_kernel':3,'codebook_groups':2,'codebook_entries':4}}

PREP = {'normalization':'per_window_per_channel','source_rate_hz':40,'target_rate_hz':100}
FIT = {'epochs':2,'patience':3,'batch_size':3,'learning_rate':.001,'threads':1,'workers':0,'selection_metric':'mae'}

class ProtocolTests(unittest.TestCase):
    def test_boundary_purge_and_sampling_never_use_target_values(self):
        starts = pd.date_range('2019-01-01',periods=3*1440,freq='min',tz='UTC')
        w = pd.DataFrame({'start_utc':starts,'end_exclusive_utc':starts+pd.Timedelta(minutes=1),
                          'quality_flat':False,'n_24h':0})
        ids = select_block(w,'2019-01-01T00:00:00Z','2019-01-04T00:00:00Z',24,10)
        self.assertEqual(len(ids),288)
        ends = time_ns(w.iloc[ids].end_exclusive_utc)
        self.assertLessEqual(ends.max()+24*3600*10**9,pd.Timestamp('2019-01-04',tz='UTC').value)
        w['n_24h'] = 999
        np.testing.assert_array_equal(ids,select_block(w,'2019-01-01T00:00:00Z','2019-01-04T00:00:00Z',24,10))
        w.loc[ids[0],'quality_flat'] = True
        self.assertEqual(len(select_block(w,'2019-01-01T00:00:00Z','2019-01-04T00:00:00Z',24,10)),287)

    def test_rejects_test_dates_previously_explored(self):
        cfg = {'signal_start_utc':'2019-01-01T00:00:00Z','signal_end_exclusive_utc':'2019-04-01T00:00:00Z',
            'final_test':{'start':'2019-03-01T00:00:00Z','end':'2019-04-01T00:00:00Z'},
            'development_folds':[],'previously_inspected_dates':['2019-03-04']}
        with self.assertRaisesRegex(ValueError,'previamente'):
            validate_protocol(cfg)

    def test_disjoint_targets_and_calendar_spread(self):
        times = np.arange(420,dtype=np.int64)*60*10**9
        ids = nonoverlap_positions(times,1)
        self.assertEqual(len(ids),7)
        self.assertTrue((np.diff(times[ids])>=3600*10**9).all())
        self.assertEqual(spread_subset(np.arange(100),5).tolist(),[0,24,49,74,99])

class DatasetTests(unittest.TestCase):
    def test_completely_misaligned_day_is_recorded_as_discard_not_zero_target(self):
        from construccion import build_day
        from sismos.procesamiento import Segment
        from obspy import Trace, UTCDateTime
        begin = UTCDateTime('2020-01-01')
        pieces = []
        for channel,offset in [('BHE',.019536),('BHN',.019500),('BHZ',.019500)]:
            tr = Trace(np.arange(3*60*40,dtype=np.int32),header={'network':'XX','station':'TEST',
                'location':'','channel':channel,'sampling_rate':40,'starttime':begin+offset})
            pieces.append(Segment(tr,'SINTETICO.ms'))
        cfg = {'pilot_id':'SINTETICO','signal_start_utc':str(begin),'signal_end_exclusive_utc':str(begin+180),
               'window_seconds':60,'stride_seconds':60,'sample_alignment_tolerance':.0001}
        values,table,rejected = build_day(pieces,[f'XX.TEST..{c}' for c in ['BHE','BHN','BHZ']],40,
                                          pd.DataFrame({'origin_utc':[]}),{'catalog_queries':[]},cfg)
        self.assertIsNone(values)
        self.assertTrue(table.empty)
        self.assertEqual(len(rejected),3)
        self.assertTrue(rejected.reason.eq('componentes_desalineadas').all())

    def test_training_statistics_and_batch_transform_ignore_held_out_signals(self):
        store = FakeStore()
        mean,scale = training_statistics(store,np.arange(6))
        np.testing.assert_allclose(mean,store.x[:6].mean(axis=(0,2)),rtol=1e-5,atol=1e-7)
        a,_ = next(iter(make_loader(store,np.arange(3),None,PREP,3)))
        store.x[6:] = 1e9
        mean2,scale2 = training_statistics(store,np.arange(6))
        self.assertEqual(mean,mean2)
        self.assertEqual(scale,scale2)
        b,_ = next(iter(make_loader(store,np.arange(3),None,PREP,3)))
        np.testing.assert_array_equal(a.numpy(),b.numpy())
        self.assertEqual(tuple(a.shape),(3,3,6000))

class TrainingTests(unittest.TestCase):
    def setUp(self):
        (ROOT / 'tmp').mkdir(exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / 'tmp')
        self.folder = Path(self.temp.name)
        self.assertTrue(self.folder.resolve().is_relative_to((ROOT / 'tmp').resolve()))
    def tearDown(self):
        self.temp.cleanup()

    def test_held_out_targets_do_not_change_training(self):
        store = FakeStore()
        targets = np.arange(12,dtype=float)%3
        states,predictions = [],[]
        for repetition in range(2):
            seed_all(12,1)
            model = model_for('supervised_transformer',model_config())
            with contextlib.redirect_stdout(io.StringIO()):
                fit_stage(model,store,np.arange(6),np.arange(6,9),targets,PREP,
                          {**FIT,'epochs':1},self.folder/str(repetition),12,torch.device('cpu'),'same')
            states.append(cpu_state(model))
            predictions.append(predict(model,store,np.arange(6,9),PREP,FIT,torch.device('cpu')))
            targets[9:] = 100000
        for name in states[0]:
            self.assertTrue(torch.equal(states[0][name],states[1][name]))
        np.testing.assert_array_equal(*predictions)

    def test_resuming_an_epoch_checkpoint_matches_continuous_training(self):
        store = FakeStore()
        targets = np.arange(12,dtype=float)%3
        final = []
        for resume in [False,True]:
            seed_all(9,1)
            model = model_for('supervised_transformer',model_config())
            folder = self.folder/('resumed' if resume else 'continuous')
            with contextlib.redirect_stdout(io.StringIO()):
                if resume:
                    fit_stage(model,store,np.arange(6),np.arange(6,9),targets,PREP,{**FIT,'epochs':1},
                              folder,9,torch.device('cpu'),'resume-signature')
                    seed_all(999,1)
                    model = model_for('supervised_transformer',model_config())
                fit_stage(model,store,np.arange(6),np.arange(6,9),targets,PREP,FIT,folder,9,
                          torch.device('cpu'),'resume-signature',resume=resume)
            final.append(cpu_state(model))
        for name in final[0]:
            self.assertTrue(torch.equal(final[0][name],final[1][name]),name)

class EvaluationTests(unittest.TestCase):
    def test_poisson_and_mae_zero_counts_and_bias(self):
        m = metrics([0,2],[0,1])
        self.assertEqual(m['mae'],.5)
        self.assertEqual(m['bias'],-.5)
        self.assertTrue(np.isfinite(m['poisson_deviance']))

    def test_paired_comparison_rejects_different_forecast_origins(self):
        p = pd.DataFrame({'fold':['x']*3,'seed':[1]*3,'horizon_hours':[1]*3,'split':['validation']*3,
            'model':['ssl_transformer','ssl_transformer','persistence'],'window_id':['a','b','a'],
            'end_exclusive_utc':['2019-01-01T00:01:00Z','2019-01-01T00:02:00Z','2019-01-01T00:01:00Z'],
            'observed':[1,1,1],'predicted':[1,1,1]})
        with self.assertRaisesRegex(ValueError,'origenes distintos'):
            paired_block_comparison(p,repetitions=10)

class DownloadTests(unittest.TestCase):
    def test_http_failure_is_not_catalog_zero(self):
        (ROOT / 'tmp').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / 'tmp') as directory:
            cfg = {'raw_dir':Path(directory).relative_to(ROOT).as_posix(),'maximum_download_bytes':1000}
            d = ArchiveDownloader(cfg)
            response = requests.Response()
            response.status_code = 404
            error = requests.HTTPError('not found',response=response)
            with patch('adquisicion.requests.get',side_effect=error):
                with self.assertRaises(requests.HTTPError):
                    d.get('https://example.invalid','missing.xml')
            self.assertFalse((Path(directory)/'missing.xml').exists())
            self.assertFalse(d.manifest['files'])

class CompleteWorkflowTests(unittest.TestCase):
    def test_synthetic_run_freeze_test_and_reuse_guard(self):
        """Solo fixtures sinteticos: no se consulta el test real de marzo."""
        results_root = ROOT / 'transformer/resultados/ampliados'
        results_root.mkdir(parents=True,exist_ok=True)
        (ROOT / 'tmp').mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as directory:
            directory = Path(directory)
            self.assertTrue(directory.resolve().is_relative_to((ROOT/'tmp').resolve()))
            data = directory/'dataset'
            data.mkdir()
            cfg = {'signal_start_utc':'2020-01-01T00:00:00Z','signal_end_exclusive_utc':'2020-01-07T00:00:00Z',
                'sampling_rate_hz':40,'channels':['BHE','BHN','BHZ'],'future_hours':[1],
                'final_test':{'start':'2020-01-05T00:00:00Z','end':'2020-01-07T00:00:00Z'},
                'development_folds':[{'id':'synthetic','train_start':'2020-01-01T00:00:00Z',
                    'train_end':'2020-01-03T00:00:00Z','validation_start':'2020-01-03T00:00:00Z',
                    'validation_end':'2020-01-05T00:00:00Z'}],'previously_inspected_dates':[]}
            data_config = directory/'data_config.json'
            write_json(data_config,cfg)
            windows,days = [],[]
            rng = np.random.default_rng(3)
            for day in pd.date_range('2020-01-01',periods=6,freq='D',tz='UTC'):
                folder = data/'dias'/day.strftime('%Y-%m-%d')
                folder.mkdir(parents=True)
                np.save(folder/'muestras.npy',rng.integers(-50,50,size=(2,3,2400),dtype=np.int32))
                for j in range(2):
                    start = day+pd.Timedelta(hours=12*j)
                    windows.append({'window_id':f'SINTETICO_{len(windows)}','sample_index':len(windows),
                        'start_utc':start.isoformat(),'end_exclusive_utc':(start+pd.Timedelta(minutes=1)).isoformat(),
                        'samples_path':relative(folder/'muestras.npy'),'shard_index':j,'sampling_rate_hz':40,
                        'quality_flat':False,'n_1h':j,'valid_1h':True})
                days.append({'day':day.strftime('%Y-%m-%d'),'accepted_windows':2,'npy_sha256':sha256(folder/'muestras.npy')})
            pd.DataFrame(windows).to_csv(data/'ventanas.csv',index=False)
            pd.DataFrame({'event_id':['SINTETICO'],'origin_utc':['2020-01-01T00:00:00Z']}).to_csv(data/'terremotos_filtrados.csv',index=False)
            write_json(data/'dataset.json',{'format_version':2,'config':cfg,'days':days,'coverage_fraction':1.,
                'source_fingerprint':'SINTETICO_SOLO_TEST','window_table_sha256':sha256(data/'ventanas.csv'),
                'events_sha256':sha256(data/'terremotos_filtrados.csv'),
                'catalog_query_coverage':[{'start_utc':'2019-12-31T00:00:00Z','end_exclusive_utc':'2020-01-08T00:00:00Z','complete':True}]})
            tc = {**model_config(),'data_config':relative(data_config),'dataset_dir':relative(data),
                'folds':['synthetic'],'seeds':[3],'horizons_hours':[1],
                'models':['ssl_transformer','supervised_transformer','lstm_reference','lstm_matched','persistence','mean'],
                'train_stride_minutes':10,'evaluation_stride_minutes':10,'exclude_flat_windows':True,
                'minimum_coverage_fraction':.9,'device':'cpu','threads':1,'workers':0,
                'pretraining':{'epochs':1,'batch_size':2,'learning_rate':.001,'mask_probability':.5,
                    'mask_span':3,'negatives':3,'temperature':.1,'diversity_weight':.1},
                'finetuning':{**FIT,'epochs':1},'lstm_reference':{**FIT,'epochs':1,'optimizer':'Adam','selection_metric':'poisson'},
                'bootstrap':{'repetitions':10,'block_days':1}}
            train_config = directory/'train_config.json'
            write_json(train_config,tc)
            run_name = 'unittest_synthetic_'+directory.name
            out = results_root/run_name
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    run_development(train_config,run_name)
                    self.assertFalse((data/'test_utilizado.json').exists())
                    freeze_run(out)
                    dest = evaluate_test(out)
                    self.assertEqual(read_json(dest/'estado.json')['status'],'completado')
                    self.assertEqual(len(pd.read_csv(dest/'resumen_modelos.csv')),6)
                    self.assertEqual(evaluate_test(out),dest)
                    claim = read_json(data/'test_utilizado.json')
                    claim['run'] = 'OTRA_EJECUCION'
                    write_json(data/'test_utilizado.json',claim)
                    with self.assertRaisesRegex(ValueError,'otra ejecucion'):
                        evaluate_test(out)
            finally:
                if out.exists():
                    self.assertTrue(out.resolve().is_relative_to(results_root.resolve()))
                    self.assertTrue(out.name.startswith('unittest_synthetic_'))
                    shutil.rmtree(out)

if __name__ == '__main__':
    unittest.main()
