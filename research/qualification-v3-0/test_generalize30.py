"""Fabricated token books and receipts only. No backbone or campaign data."""
import unittest
from generalize30 import _expected, _score, follow, schedule, verify


def artificial():
    patterns = dict(query=[[[i], "key", [7], "relation", [8]] for i in range(1,5)],
                    store=[[[i], "relation", [7], "key", [9], "value", [10]] for i in range(1,5)])
    book = dict(split="naturalA", markers=dict(nl=patterns),groups=[],competitors=[])
    for i in range(32):
        book["competitors"].append(dict(K=400+i,R=450+i,A=[500+i],variant=i%8))
    for j in range(12):
        size = 1 + j%4
        book["groups"].append(dict(group=j,variant=j%8,K=50+j,R=90+j,J=120+j,T=150+j,
                                   absent=170+j,A=[220+j]*size,B=[250+j]*size,
                                   U=[280+j]*size,D=[310+j]*size,X=[340+j],Y=[370+j],
                                   irrelevant=[11,50+j],ambiguous=[12,120+j],delay_order=list(range(32))))
    return book


def trace(y=None):
    on = y is not None
    y = y if on else [16]*4
    steps = [dict(winner=t,raw=t,runner=30,lead=1.,member=on,active=on,status="ok" if on else "missing",
                  confidence=.2 if on else -3.,delta_norm=1. if on else 0.,g=.8 if on else 0.,alpha=1.,
                  stop=float(i==len(y)-1) if on else 0.) for i,t in enumerate(y)]
    return dict(active=y,active_steps=steps,abstain=not on)


def receipts(book):
    data = []
    for lane,history,question,target in schedule(book):
        j,a,d,v,task = lane
        events = [dict(n=1,facts=1,status="ok",parsed=_expected(x)) for x in history]
        r = dict(group=j,seed=201,split=book["split"],task=task,a=a,delay=d,variant=v,writes=events,
                 query=question["ids"],parsed=_expected(question),target=target,zero=trace(),**trace(target))
        if task=="compose":
            answer = book["groups"][j]["Y" if a else "X"]
            r["second_target"] = answer
            r["active_second"] = dict(query=follow(book,j,r["active"])["ids"],**trace(answer))
            r["zero_second"] = dict(query=follow(book,j,r["zero"]["active"])["ids"],**trace())
        data.append(r)
    return data


class NaturalTests(unittest.TestCase):
    def setUp(self):
        self.book = artificial()
        self.rows = receipts(self.book)

    def test_shape_and_grouping(self):
        self.assertEqual(len(self.rows),288)
        result = _score(self.book,self.rows)
        self.assertTrue(result["pass"])
        self.assertEqual(result["latest0"]["exact"]["groups"],12)
        self.assertEqual(result["unchanged32"]["lengths"]["2"]["groups"],3)
        self.assertEqual(result["latest0"]["vs_donor"]["ci95"],[1.,1.])

    def test_reject_changed_truth_and_duplicate(self):
        self.rows[0]["target"] = [60]
        with self.assertRaises(ValueError):
            verify(self.book,self.rows)
        with self.assertRaises(ValueError):
            verify(self.book,self.rows[1:]+[self.rows[-1]])

    def test_second_query_must_follow_actual_first_token(self):
        item = next(r for r in self.rows if r["task"]=="compose")
        item.update(trace([82]))
        with self.assertRaises(ValueError):
            verify(self.book,self.rows)
        item["active_second"]["query"] = follow(self.book,item["group"],[82])["ids"]
        result = _score(self.book,self.rows)
        self.assertAlmostEqual(result["compose"]["both"]["mean"],23/24)

    def test_swapped_and_false_activation_failures(self):
        for row in self.rows:
            if row["task"]=="latest" and row["delay"]==32:
                group = self.book["groups"][row["group"]]
                row.update(trace(group["B" if row["a"] else "A"]))
            if row["task"]=="irrelevant":
                row.update(trace([80]))
        result = _score(self.book,self.rows)
        self.assertFalse(result["pass"])
        self.assertFalse(result["checks"]["latest32_retention"])
        self.assertFalse(result["checks"]["irrelevant"])
        self.assertEqual(result["latest32"]["vs_donor"]["mean"],-1.)
