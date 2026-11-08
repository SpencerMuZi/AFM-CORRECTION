import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest

from afm_qwen.common import run_lock
from run_dino_parallel import schedule, prepare_output, latest_progress


CHILD = """
import json,os,sys,time
from pathlib import Path
output=Path(sys.argv[1]);output.mkdir(parents=True,exist_ok=True)
start=time.monotonic()
(output/'started.json').write_text(json.dumps({'start':start,'gpu':os.environ['CUDA_VISIBLE_DEVICES']}))
time.sleep(float(sys.argv[2]))
(output/'train_fixture.jsonl').write_text(json.dumps({'optimizer_step':2,'loss':.1})+'\\n')
(output/'done.json').write_text(json.dumps({'start':start,'end':time.monotonic(),'gpu':os.environ['CUDA_VISIBLE_DEVICES']}))
"""


def fixture_job(root, name, command=None):
    output = Path(root)/name
    return dict(name=name, output=output, steps=2, prepare_output=False,
                command=command or [sys.executable,"-c",CHILD,str(output),".7"])


class ParallelTests(unittest.TestCase):
    def test_multiple_gpus_slots_and_dynamic_queue(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            jobs=[fixture_job(root,f"job{i}") for i in range(9)]
            code=schedule(jobs,[0,1],2,root/"logs",os.environ.copy(),progress_every=100,min_free_gib=0)
            self.assertEqual(code,0)
            records=[json.loads((j["output"]/"done.json").read_text()) for j in jobs]
            self.assertEqual({r["gpu"] for r in records},{"0","1"})
            peak=0
            for r in records:
                t=r["start"]+.001
                running=[q for q in records if q["start"]<=t<q["end"]]
                peak=max(peak,len(running))
                for gpu in ("0","1"):
                    self.assertLessEqual(sum(q["gpu"]==gpu for q in running),2)
            self.assertEqual(peak,4)
            status=json.loads((root/"logs/status.json").read_text())
            self.assertEqual(status["status"],"complete")
            self.assertEqual(len(status["completed"]),9)

    def test_failure_stops_pool_and_preserves_unstarted_jobs(self):
        unrelated=subprocess.Popen([sys.executable,"-c","import time;time.sleep(30)"])
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root=Path(tmp)
                jobs=[fixture_job(root,"failure",[sys.executable,"-c","import time,sys;time.sleep(.1);sys.exit(3)"]),
                      fixture_job(root,"running",[sys.executable,"-c","import time;time.sleep(30)"]),
                      fixture_job(root,"pending")]
                start=time.monotonic()
                self.assertEqual(schedule(jobs,[0],2,root/"logs",os.environ.copy(),progress_every=100,min_free_gib=0),1)
                self.assertLess(time.monotonic()-start,10)
                self.assertIsNone(unrelated.poll())
                status=json.loads((root/"logs/status.json").read_text())
                self.assertEqual(status["status"],"failed")
                self.assertEqual(status["pending"],["pending"])
                self.assertFalse((root/"pending/started.json").exists())
        finally:
            unrelated.terminate();unrelated.wait()

    def test_interrupt_only_own_process_groups(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            command=[sys.executable,"-c","import os,signal,time;time.sleep(.1);os.kill(os.getppid(),signal.SIGINT);time.sleep(30)"]
            jobs=[fixture_job(root,"signal",command),fixture_job(root,"pending")]
            self.assertEqual(schedule(jobs,[0],1,root/"logs",os.environ.copy(),progress_every=100,min_free_gib=0),130)
            status=json.loads((root/"logs/status.json").read_text())
            self.assertEqual(status["status"],"interrupted")
            self.assertEqual(status["pending"],["pending"])

    def test_archive_only_checkpoint_free_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)/"run";output.mkdir()
            (output/"old.log").write_text("retain me")
            archived=prepare_output(output)
            self.assertEqual((archived/"old.log").read_text(),"retain me")
            self.assertTrue(output.is_dir())
            (output/"last").mkdir();(output/"last/state.pt").touch()
            self.assertIsNone(prepare_output(output))

    def test_active_output_is_not_archived(self):
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)/"run"
            with run_lock(output):
                (output/"old.log").write_text("active")
                with self.assertRaises(RuntimeError):prepare_output(output)
                self.assertTrue((output/"old.log").exists())

    def test_progress_ignores_previous_sessions_and_partial_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);old=root/"train_1.jsonl"
            old.write_text('{"optimizer_step":1000}\n')
            self.assertEqual(latest_progress(root,{old},500)["optimizer_step"],500)
            (root/"train_2.jsonl").write_text('{"optimizer_step":510,"loss":0.1}\n{"optimizer_step":')
            self.assertEqual(latest_progress(root,{old},500)["optimizer_step"],510)


if __name__ == "__main__":
    unittest.main()
