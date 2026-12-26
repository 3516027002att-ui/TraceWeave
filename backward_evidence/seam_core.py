"""Exact conditional suffix repair for a pinned byte-level tokenizer.

This is an experimental algorithm for append-only TEXT input (not generator
IDs).  The stream's observable output is a tail patch on native IDs and original
Unicode offsets. A rooted fork holds the same immutable base by reference.
All new spellings, controls and offsets still go through the native tokenizer.
"""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass
from operator import itemgetter
from bisect import bisect_left
from pathlib import Path
import re, json, hashlib
import regex, tokenizers
from evidence_units import TOKENIZER, Tokenizer

SHA="06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523"
# Small closed alphabet: NFC is the identity on arbitrary strings over it.
# No decomposed marks, no Hangul jamo. '<' is separately monitored.
EXTRA='，、。；（）：《》“”–→§─—　×├·│≈└µ≤｜★？°↓①②•👍−≥「」…₀ζ③⚠️💩’⇄ωπ⌘④↩σ！±²'
UNSAFE = re.compile(r'[^\x00-\x7f\u4e00-\u9fff'+re.escape(EXTRA)+r']')
END = regex.compile(r'\p{N}|\p{L}(?=[^\p{L}])')
NONL = regex.compile(r'[^\p{L}]')
START=itemgetter(1)

def tokenizer():
    data=TOKENIZER.read_bytes()
    if hashlib.sha256(data).hexdigest()!=SHA or tokenizers.__version__!='0.23.2':
        raise ValueError('Validate the tokenizer and pinned split rules before using suffix repair')
    return Tokenizer.from_file(str(TOKENIZER))

def controls(tk):
    spec=tuple(x.content for x in tk.get_added_tokens_decoder().values())
    assert len(spec)==33 and all(a.startswith('<') and '<' not in a[1:] for a in spec)
    return re.compile('|'.join(map(re.escape,spec))),max(map(len,spec))

def encode(tk,s,a=0):
    enc=tk.encode(s,add_special_tokens=False)
    return [(k,a+i,a+j) for k,(i,j) in zip(enc.ids,enc.offsets)]

@dataclass(frozen=True,slots=True)
class Root:
    text:str=''
    tokens:tuple=()
    floor:int=0
    letters:int=0
    fallback:bool=False
    lt:int=-1

class Stream:
    """Only root and local tail live past an append. append() returns (pop,push).
    floor is a certified pretoken boundary. letters starts the final letter run.
    A BPE cut is attempted ONLY after >=2 letters of that run to avoid a future
    apostrophe-contraction split. Empty/unusual input is checked by full replay.
    """
    __slots__=('tk','ctrl','mode','root','limit','text','tail','n','floor',
               'letters','fallback','lt','counts','width')
    def __init__(self,tk,ctrl,mode='join',root=Root(),counts=None,width=2):
        assert mode in ('join','floor','all','split','one')
        assert width>=1
        self.tk=tk
        self.ctrl=ctrl
        self.mode=mode
        self.root=root
        self.limit=len(root.tokens)
        self.text=[]
        self.tail=[]
        self.n=len(root.text)
        self.floor=root.floor
        self.letters=root.letters
        self.fallback=root.fallback
        self.lt=root.lt
        self.counts=counts
        self.width=width
    def size(self): return self.limit+len(self.tail)
    def item(self,i):
        return self.root.tokens[i] if i<self.limit else self.tail[i-self.limit]
    def suffix(self,a):
        b=len(self.root.text)
        if a>=b: return ''.join(self.text[a-b:])
        return self.root.text[a:]+''.join(self.text)
    def materialize(self):
        return self.root.tokens[:self.limit]+tuple(self.tail)
    def snapshot(self):
        return Root(self.suffix(0),self.materialize(),self.floor,self.letters,self.fallback,self.lt)
    def locate(self,a):
        if not a: return 0
        # Search only the changed part, unless the root itself has to be reopened.
        if self.limit and self.root.tokens[self.limit-1][1]>=a:
            return bisect_left(self.root.tokens,a,0,self.limit,key=START)
        return self.limit+bisect_left(self.tail,a,key=START)
    def _prepare(self,s,prev,old):
        if self.fallback or UNSAFE.search(s):
            self.fallback=True
            return 0
        if self.lt>=0 or '<' in s:
            # Only a complete control can change this prefix. If a future
            # chunk completes it we are allowed to retract prior output.
            pending=self.suffix(self.lt) if self.lt>=0 else s
            if self.ctrl[0].search(pending):
                self.fallback=True
                return 0
            i=pending.rfind('<')
            self.lt=self.n-(len(pending)-i) if i>=0 and len(pending)-i<self.ctrl[1] else -1
        x=prev+s
        shift=old-len(prev)
        floor=self.floor
        for m in END.finditer(x):
            b=shift+m.end()
            self.floor=b
            if b<=old: floor=b
        for m in NONL.finditer(s):
            self.letters=old+m.end()
        return floor
    def _encode(self,a,s):
        z=encode(self.tk,s,a)
        d=self.counts
        if d is not None:
            d['calls']+=1
            d['encoded_ids']+=len(z)
            d['encoded_chars']+=len(s)
            d['encoded_bytes']+=len(s.encode())
        return z
    def append(self,s):
        if not s: return 0,[]
        d=self.counts
        n=self.size()
        old=self.n
        prev=(self.text[-1] if self.text else self.root.text[-1:] if old else '')
        self.n+=len(s)
        self.text.extend(s)
        letters=self.letters
        mode=self.mode
        if mode=='all':
            a=j=0
        elif mode=='split':
            a,j=old,n
        elif mode=='one':
            # Deliberately weak: reopen one last complete character-aligned unit.
            j=max(n-1,0)
            while j and self.item(j-1)[2]>self.item(j)[1]: j-=1
            a=self.item(j)[1] if j<n else 0
        else:
            a=self._prepare(s,prev,old)
            j=n if a==old else self.locate(a)
        z=None
        if mode=='join' and not self.fallback and a<old and old-letters>2:
            width=self.width
            while n-width>j:
                i=n-width
                while i>j and self.item(i-1)[2]>self.item(i)[1]: i-=1
                pos=self.item(i)[1]
                if i<=j or pos<letters+2: break
                first=self.item(i)
                candidate=self._encode(pos,self.suffix(pos))
                if d is not None: d['trials']+=1
                # Identical first token + identical preceding token pair implies
                # no crossing merge at this cut inside the unchanged letter run.
                if candidate and candidate[0]==first:
                    a,j,z=pos,i,candidate
                    if d is not None: d['joins']+=1
                    break
                if d is not None: d['retry']+=1
                width=max(width*2,n-i+1)
        if z is None:
            z=self._encode(a,s if a==old else self.suffix(a))
        reread=old-a
        common=0
        while j<n and common<len(z) and self.item(j)==z[common]:
            common+=1
            j+=1
        remove=n-j
        add=z[common:] if common else z
        if j<self.limit:
            self.limit=j
            self.tail.clear()
        elif j<n: del self.tail[j-self.limit:]
        self.tail.extend(add)
        if d is not None:
            d['updates']+=1
            d['new_chars']+=len(s)
            d['new_bytes']+=len(s.encode())
            d['fallback']+=int(self.fallback)
            d['retracted_ids']+=remove
            d['pushed_ids']+=len(add)
            d['max_retracted']=max(d['max_retracted'],remove)
            d['max_reopen_chars']=max(d['max_reopen_chars'],reread)
            d['full_output_ids']+=self.size()
            d['max_private_ids']=max(d['max_private_ids'],len(self.tail))
            d['root_pops']+=max(0,min(n,len(self.root.tokens))-j) if self.limit==j and remove else 0
        return remove,add
