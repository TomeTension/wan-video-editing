"""Verify the completed local R7 experiment, independently of synthetic unit tests."""
import math
import unittest
import zipfile
from contextlib import closing
import imageio_ffmpeg
import numpy as np
from PIL import Image

from evidence import (AUDIT,VAL,R7,R6,RESULTS,PROBES,REPORT,EVIDENCE,VIS,SCENES,
                      EVENTS,SWAP,CORE,OLD,NEW,rgb_path,rows,read)
from branches import sha,hash_arr
from report import PAIRS


def color(rgb):
    r,g,b=rgb.astype(np.int16).transpose(3,0,1,2)
    return (2*r-g-b)/510.


class LocalRun(unittest.TestCase):
    def test_01_supplied_files_untouched(self):
        with zipfile.ZipFile(R7/"R7_ablation.zip") as bank:
            for item in bank.infolist():
                data=(R7/item.filename.split("/")[-1]).read_bytes()
                self.assertEqual(sha(data),sha(bank.read(item)))
        setup=read(RESULTS/"wan_setup/setup.json")
        old=read(R6/"data/setup.json")
        for key in ("model","prompts","steps","cfg","seed","timesteps","sigmas","noise_sha256","precision","mask"):
            self.assertEqual(setup[key],old[key])
        self.assertFalse(read(R6/"protocol.json")["astd"])

    def test_02_text_and_reproduction(self):
        plain=read(R7/"text/red.json")
        self.assertEqual(plain["prompts"],read(R6/"data/prompts.json")["prompts"])
        self.assertEqual(plain["red_sha256"],hash_arr(np.load(R7/"text/red.npy")))
        red_trace=read(RESULTS/"car-turn/verify_mask.json")
        self.assertEqual(red_trace["nfe"],48)
        np.testing.assert_array_equal(np.load(rgb_path("car-turn","mask")),np.load(rgb_path("car-turn","verify_mask")))
        for s in SCENES:
            identity=read(RESULTS/s/"identity.json")
            self.assertEqual(identity["red_key"],plain["red_sha256"])
            self.assertEqual(identity["text"][0],plain["negative_sha256"])
            self.assertEqual(identity["text"][2],plain["white_sha256"])
            self.assertEqual(identity["r6_trace"],sha((VAL/s/"arms/trace.json").read_bytes()))
            self.assertEqual(identity["weights"],hash_arr(np.load(VAL/s/"arms/weights.npy")))
            self.assertEqual(identity["source"],hash_arr(np.load(VAL/s/"src.npy")))

    def test_03_cached_energies(self):
        meta=read(AUDIT/"summary.json")
        self.assertEqual(meta["new_nfe"],0)
        self.assertLess(meta["dev"]["raw_ler_max_err"],1e-10)
        self.assertLess(meta["dev"]["weights_max_err"],1e-6)
        r6=rows(R6/"data/direction_energy.csv")
        for i,r in enumerate(rows(AUDIT/"dev_steps.csv")):
            self.assertAlmostEqual(float(r["raw_total"]),float(r6[i]["total"]),places=6)
        for path in (AUDIT/"dev_steps.csv",PROBES/"local_steps.csv"):
            for r in rows(path):
                self.assertAlmostEqual(float(r["ler_time_pp"])+float(r["ler_space_pp"]),float(r["ler_change_pp"]),places=10)
                self.assertAlmostEqual(sum(float(r["bg_"+k]) for k in ("scale","time","space")),float(r["bg_change"]),places=9)
                self.assertAlmostEqual(float(r["cov_m2_bg"])/float(r["kappa"])**2,
                                       float(r["ler_change_pp"])/100,places=10)
        self.assertEqual(len(rows(PROBES/"local_frames.csv")),75)
        self.assertEqual(len(rows(AUDIT/"dev_frames.csv")),100)

    def test_04_dynamics_and_wording(self):
        self.assertEqual(len(rows(PROBES/"cross.csv")),135)
        for r in rows(PROBES/"cross.csv"):
            self.assertLess(float(r["relative_to_sum"]),5.e-6)
        for s in SCENES:
            trace=read(VAL/s/"arms/trace.json")
            k=trace["event"]
            self.assertEqual(k,EVENTS[s])
            self.assertEqual(k,next(i for i in range(2,20) if trace["support"][i]>1.2*sum(trace["support"][:2])/2))
            values=rows(RESULTS/"dynamics.csv",scene=s)
            self.assertEqual([int(r["step"]) for r in values],list(range(max(k,4,SWAP[s])+1)))
            for i,r in enumerate(values):
                self.assertLess(abs(float(r["support"])-trace["support"][i]),1.e-5)
                if i:
                    a=values[i-1]
                    ratio=float(r["bg"])/float(a["bg"])/(float(r["fg"])/float(a["fg"]))
                    self.assertAlmostEqual(math.log(ratio),float(r["log_odds_change"]),places=10)
            key=read(RESULTS/s/"identity.json")["red_key"]
            with np.load(RESULTS/s/("probe_"+key+".npz")) as bank,np.load(RESULTS/s/"prefix_energy.npz") as energies:
                self.assertEqual(len(bank.files),9)
                for i in [0,k-1,k]:
                    d,c,h=(bank[f"{name}_{i}"].astype(float) for name in "dch")
                    np.testing.assert_allclose(d,c+h,atol=1.e-6)
                    np.testing.assert_allclose(np.square(d[0]).sum(axis=0),energies[f"e_{i}"],atol=1.e-12)
            signal,=rows(EVIDENCE/"events.csv",scene=s)
            self.assertAlmostEqual(float(signal["J"]),float(values[k]["log_odds_change"]))
            self.assertAlmostEqual(float(signal["H_pp"])/100,float(signal["c_fg_keep"])-float(signal["h_bg_keep"]))

    def test_05_fork_inputs_and_precision(self):
        for s in SCENES:
            p=RESULTS/s
            k=EVENTS[s]
            identity=read(p/"identity.json")
            same=set()
            for arm in NEW:
                rec=read(p/(arm+".json"))
                self.assertEqual(rec["base_key"],identity["base_key"])
                self.assertEqual(rec["code"],identity["version"])
                self.assertEqual((rec["eta"],rec["seed"],rec["alias"]),(2.8125,42,None) if arm!="red_mask" or rec["cut"] is not None else (2.8125,42,"red"))
                if arm in ("red","red_mask","late_red","late_red_mask"):
                    self.assertEqual(identity["red_key"],rec["red_key"])
                if arm in ("red","red_mask"): continue
                cut=4 if arm=="fixed4" else SWAP[s] if arm=="timing_swap" else k
                if cut==k: same.add(rec["branch_input"])
                self.assertEqual(rec["cut"],cut)
                self.assertEqual([r["step"] for r in rec["steps"]],list(range(cut,20)))
                self.assertEqual(rec["nfe"],3*(19-cut))
                self.assertEqual(rec["standalone"],61 if arm.startswith("late_red") else 60)
                self.assertEqual(rec["plain"],arm.startswith("late_red"))
            self.assertEqual(len(same),1)
            a,b=(read(p/(arm+".json")) for arm in ("red","red_mask"))
            self.assertEqual(a["red_event"],b["red_event"])
            self.assertEqual(a["red_event"],next((i for i in range(2,20) if a["support"][i]>a["threshold"]),None))
            self.assertEqual(b["cut"],a["red_event"])
            self.assertEqual(a["nfe"],57)
            self.assertEqual(b["nfe"],3*(19-b["cut"]) if b["cut"] is not None else 0)

    def test_06_local_matching(self):
        for s in SCENES:
            arm0=None
            for key in ("scalar","frame","shift_frame"):
                doc=read(RESULTS/s/(key+".json"))
                head=doc["steps"][0]
                if not arm0: arm0=head
                for k in ("target_by_frame","raw_by_frame"):
                    self.assertEqual(head[k],arm0[k])
                for row in doc["steps"]:
                    applied=np.array(row["applied_by_frame"])
                    goal=np.array(row["target_by_frame"])
                    self.assertEqual(len(goal),5)
                    self.assertLess(abs(np.linalg.norm(applied)/np.linalg.norm(goal)-1),2e-5)
                    if key!="scalar": np.testing.assert_allclose(applied,goal,rtol=2.e-5,atol=2.e-7)

    def test_07_direct_pixel_metrics(self):
        full=rows(REPORT/"videos.csv")
        frames=rows(REPORT/"frames.csv")
        self.assertEqual(len(full),140)
        self.assertEqual(len(frames),2380)
        for s in SCENES:
            fg=np.load(VAL/s/"roi.npy")
            roi_sha=sha((VAL/s/"roi.npy").read_bytes())
            refs={name:color(np.load(rgb_path(s,key))) for name,key in [("source","source"),("white","W0")]}
            for k in OLD+NEW:
                y=np.load(rgb_path(s,k))
                self.assertEqual((y.shape,y.dtype),((17,256,448,3),np.uint8))
                c=color(y)
                for ref,x in refs.items():
                    r,=[v for v in full if v["scene"]==s and v["arm"]==k and v["reference"]==ref]
                    self.assertEqual(r["roi_sha"],roi_sha)
                    self.assertEqual(r["rgb"],hash_arr(y))
                    self.assertAlmostEqual(float(r["red_gain"]),(c-x)[fg].mean(),places=11)
                    self.assertAlmostEqual(float(r["net"]),(c-refs["white"])[fg].mean(),places=11)
                    self.assertAlmostEqual(float(r["bg_red_abs"]),abs(c-x)[~fg].mean(),places=11)
                    self.assertAlmostEqual(float(r["high_red_fraction"]),((y[...,0][fg]>234.6)&(c[fg]>.5)).mean())
                    series=[float(z["red_gain"]) for z in frames if z["scene"]==s and z["arm"]==k and z["reference"]==ref]
                    self.assertAlmostEqual(float(r["flicker"]),np.abs(np.diff(series)).mean(),places=11)

    def test_08_comparisons(self):
        rs=rows(REPORT/"pairs.csv")
        self.assertEqual(len(rs),2*len(SCENES)*len(PAIRS))
        scores={(r["scene"],r["arm"]):r for r in rows(REPORT/"videos.csv",reference="source")}
        for r in rs:
            self.assertNotEqual(r["status"],"missing")
            a,b=(scores[r["scene"],r[k]] for k in ("arm","control_arm"))
            ok=all(float(u["net"])>=.05 and float(u["red_gain"])>0 for u in (a,b))
            matched=ok and abs(float(a["net"])/float(b["net"])-1)<=.05+1.e-12
            self.assertEqual(matched,r["match"]=="True")
            self.assertEqual(matched and r["weak_reconstruction"]=="False",r["usable"]=="True")
        for r in rows(REPORT/"decomposition.csv"):
            for key in ("B","R"):
                self.assertAlmostEqual(sum(float(r[key+"_"+k]) for k in ("scale","between_frames","within_frame")),float(r[key+"_total"]),places=11)
        for r in rows(REPORT/"interactions.csv"):
            for key in ("B","R"):
                self.assertAlmostEqual(float(r[key+"_bright_gate_effect"])-float(r[key+"_red_gate_effect"]),float(r[key+"_interaction"]),places=11)
        for rec in rows(EVIDENCE/"sensitivity.csv",tolerance="0.05"):
            self.assertEqual(int(rec["n"]),read(REPORT/"summary.json")["source"][rec["contrast"]]["usable"])
        for rec in rows(EVIDENCE/"common_means.csv",criterion="late_both"):
            clips=[z["scene"] for z in rows(REPORT/"interactions.csv",reference=rec["reference"],
                                            contrast="late_red",both_gate_pairs_usable="True")]
            self.assertEqual(rec["scenes"].split(),clips)
            arm,control=rec["contrast"].split("_vs_")
            b={(z["scene"],z["arm"]):float(z["bg_red_abs"]) for z in rows(REPORT/"videos.csv",reference=rec["reference"])}
            self.assertAlmostEqual(float(rec["B_mean"]),np.mean([b[s,arm]/b[s,control]-1 for s in clips]),places=12)
        for rec in rows(EVIDENCE/"timing.csv"):
            obs={r["arm"]:r for r in rows(REPORT/"videos.csv",scene=rec["scene"],reference=rec["reference"])}
            for key,field in [("R","red_gain"),("B","bg_red_abs"),("flicker","flicker")]:
                interaction=sum(sign*float(obs[arm][field]) for arm,sign in
                                (("mask",1),("fixed4",-1),("stop",-1),("fixed",1)))
                self.assertAlmostEqual(float(rec[key+"_interaction"]),interaction,places=11)

    def test_09_cost_accounting(self):
        b=read(EVIDENCE/"billing.json")
        self.assertEqual(b["stages"]["probe"]["nfe"],75)
        self.assertEqual(b["stages"]["core"]["nfe"],1443)
        self.assertEqual(b["stages"]["verify"]["nfe"],48)
        self.assertEqual(sorted(EVENTS.values()),sorted(SWAP.values()))
        self.assertEqual(sum(20-k for k in EVENTS.values()),85)
        red=sum(read(RESULTS/s/(arm+".json"))["nfe"] for arm in ("red","red_mask") for s in SCENES)
        self.assertEqual(b["new_calls"],1518+48+243+red)
        self.assertEqual(sum(int(r["new_calls"]) for r in rows(EVIDENCE/"costs.csv")),b["new_calls"])

    def test_10_displays(self):
        from scores import render
        self.assertEqual((R7/"scores.md").read_text(encoding="utf8"),render())
        page=(R7/"review.html").read_text(encoding="utf8")
        self.assertIn((EVIDENCE/"review_data.json").read_text(encoding="utf8"),page)
        for s in SCENES:
            for k in ("source",*OLD,*NEW):
                with Image.open(VIS/"previews"/s/(k+".jpg")) as im:
                    self.assertEqual(im.size,(448,256*17))
                    im.verify()
        for name in ("space","time","words"):
            with closing(imageio_ffmpeg.read_frames(str(VIS/(name+".mp4")))) as video:
                meta=next(video)
                self.assertEqual(meta["fps"],12)
                self.assertEqual(sum(1 for _ in video),17)
        for name in ("space","time","words","spatial","events","contrasts","trajectories"):
            with Image.open(VIS/(name+".png")) as im: im.verify()


if __name__=="__main__":
    unittest.main(verbosity=2)
