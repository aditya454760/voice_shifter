import unittest,tempfile,shutil,subprocess
from unittest.mock import patch
import lab,worker,listening
from audio_lab import *

class Test(unittest.TestCase):
    def test_permission(self):
        c = read(lab.ROOT/"study.example.json")
        with self.assertRaises(ValueError):
            lab.require_permission(c)
        c.update(consent_verified=True, consent_record="fixture",
                 operator_terms_v1_accepted=True, consent_expires="2099-01-01")
        lab.require_permission(c)
        for change in (dict(consent_withdrawn=True), dict(consent_verified=False),
                       dict(consent_record=" "), dict(operator_terms_v1_accepted=False),
                       dict(consent_expires="2000-01-01"), dict(consent_expires="")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                lab.require_permission({**c, **change})

    def test_guard(self):
        import sys
        subprocess.run([sys.executable, "-I", str(lab.ROOT/"offline_worker.py"), "--test"], check=True)

    def test_prosody(self):
        import prosody, json
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder)/"tone.wav"
            tone = .2*np.sin(2*np.pi*200*np.arange(16000)/16000)
            write(f, np.r_[tone, np.zeros(4800), tone], 16000)
            result = prosody.summarize(f)
            json.dumps(result)
            self.assertAlmostEqual(result["overall"]["pitch"], 200, delta=3)
            self.assertEqual(result["gaps"], [(1., 1.3)])

    def test_chatter_only(self):
        with tempfile.TemporaryDirectory() as folder:
            b = Path(folder)
            save(b/"runtime.json", {"chatter":dict(python="python",weights="weights",device="cpu")})
            with patch.object(lab,"checked"), patch.object(subprocess,"run") as run:
                lab.generate(b,b/"run45",("chatter",))
                run.assert_called_once()
                self.assertEqual(run.call_args.args[0][1:3],["-I",str(lab.ROOT/"offline_worker.py")])

    def test_pitch(self):
        x=.2*np.sin(2*np.pi*200*np.arange(32000)/16000)
        self.assertAlmostEqual(features(x.astype("float32"))["f0_hz"],200,delta=3)
    def test_numbers(self):
        self.assertTrue(score("ten","then",[["ten","10"]])["missing"])
        self.assertFalse(score("ten","10",[["ten","10"]])["missing"])
        self.assertTrue(score("ten","100",[["ten","10"]])["missing"])
        self.assertNotEqual(norm("à¤¸à¤¾à¤¤"),norm("à¤¸à¤¤"))
    def test_paths(self):
        row=dict(lang="mix",route="hi",text="new")
        args=lambda m:worker.arguments(m,row,"r","human","asr")
        self.assertEqual(args("chatter"),dict(text="new",language_id="hi",audio_prompt_path="r"))
        self.assertEqual(args("reference"),dict(text="new",reference_wav_path="r"))
        self.assertEqual(args("verified")["prompt_text"],"human")
        self.assertEqual(args("auto")["prompt_text"],"asr")
        self.assertEqual(args("auto")["prompt_wav_path"],"r")
    def test_control(self):
        root=Path(__file__).parent
        with tempfile.TemporaryDirectory() as tmp:
            b=Path(tmp)
            d=b/"run45"
            c=read(root/"study.example.json")
            with self.assertRaises(ValueError): lab.validate(c,b)
            for name in ["ref","anchor","sample"]:
                text="The garden is quiet today and the children are reading their books under a tree. "*14 if name=="ref" else "Please set a timer for ten minutes."
                voice="rms" if name=="sample" else "slt"
                subprocess.run(["ffmpeg","-v","error","-f","lavfi","-i",f"flite=text='{text}':voice={voice}","-t","45",str(b/(name+".wav"))],check=True)
            c.update(operator_terms_v1_accepted=True,consent_expires="2099-01-01",reference="ref.wav",consent_verified=True,same_speaker=True,independent_takes=True,clean_reviewed=True,consent_record="synthetic fixture",tests=c["tests"][:1])
            c["tests"][0]["held"]="anchor.wav"
            c["windows"][0]["verified"]="fixture transcript"
            c["approved_hashes"]=[digest(b/n) for n in ["ref.wav","anchor.wav"]]
            save(b/"study.json",c)
            with patch.object(lab,"whisper"),patch.object(lab,"recognize",return_value={"en":"fixture ASR"}):
                lab.prepare(c,b,d)
            p=lab.checked(b,d)
            self.assertEqual(len(p["jobs"]),4)
            original = p["tests"][0]["text"]
            p["tests"][0]["text"] = "Unapproved text"
            save(d/"plan.json", p)
            with self.assertRaisesRegex(ValueError, "scripts"):
                lab.checked(b, d)
            p["tests"][0]["text"] = original
            save(d/"plan.json", p)
            for j in p["jobs"]:
                f=d/(j["name"]+".wav")
                shutil.copy(b/"sample.wav",f)
                save(f.with_suffix(".json"),dict(sha256=digest(f)))
            listening.blind(d,p,list(lab.outputs(d,p)))
            page=(d/"listen"/"index.html").read_text(encoding="utf8")
            self.assertEqual(page.count("<article"),4)
            self.assertNotIn("chatter",page)
            save(b/"mock.json",{k:{f:"yes" if f=="numbers_correct" else "4" for f in listening.FIELDS} for k in read(d/"key.json")})
            listening.ratings(d,[b/"mock.json"])
            self.assertEqual(read(d/"listener_means.json")["auto-0"]["identity"],4)
            with (b/"ref.wav").open("ab") as fp: fp.write(b"x")
            with self.assertRaises(ValueError): lab.checked(b,d)
if __name__=="__main__": unittest.main()
