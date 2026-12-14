import copy,json,tempfile,unittest
from pathlib import Path
from paired_evaluation import summarize,select_documents,METHODS

class PairedTests(unittest.TestCase):
    def test_same_ids_for_both_metrics_exclude_length_and_partial_scores(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            rows=[{'id':str(i),'source_sha256':str(i)} for i in range(4)]
            (root/'sources.json').write_text(json.dumps(rows))
            template={'complete':True,'result':{'baseline':{'attempts':[{'finish_reason':'stop'}],'response':'a'},'graph':{'relations_response':'a'}}}
            for row in rows:
                p=root/'records'/row['id'];p.mkdir(parents=True)
                v=copy.deepcopy(template);v['source_sha256']=row['source_sha256']
                if row['id']=='2':v={'complete':False,'error':'length'}
                if row['id']=='3':v['result']['baseline']['attempts'][0]['finish_reason']='length'
                (p/'extract.json').write_text(json.dumps(v))
                for m in METHODS:
                    scores={'factual_precision':.5 if m==METHODS[0] else .75,'context_recall':.4 if m==METHODS[0] else .8}
                    if row['id']=='1' and m!=METHODS[0]:scores.pop('context_recall')
                    (p/(m+'.json')).write_text(json.dumps({'scores':scores,'errors':{}}))
            result=summarize(root)
            self.assertEqual(result['joint_extraction_documents'],2)
            self.assertEqual(len(result['extraction_exclusions']),2)
            for comparison in result['comparisons'].values():
                self.assertEqual(comparison['ids'],['0'])
                self.assertEqual(comparison['metrics']['factual_precision']['delta_pp'],25)
                self.assertEqual(comparison['metrics']['context_recall']['delta_pp'],40)
            path=root/'records/0/extract.json';v=json.loads(path.read_text());v['source_sha256']='wrong';path.write_text(json.dumps(v))
            with self.assertRaisesRegex(ValueError,'identity'):select_documents(root,rows)

if __name__=='__main__':unittest.main()
