#include <vector>
#include <string>
#include <set>
#include <map>
#include <stdexcept>
#include <functional>
#include <cctype>
#include <string.h>
#include "fmt/core.h"
#include <fmt/format.h>
#include "format.hpp"
#include "readConfig.hpp"
#include <libconfig.h>
using namespace std;

namespace {

// ---- lookup helpers: accept neighbouring numeric types so `runSim = 1;` (int)
// or a float written for an int field still applies instead of silently keeping
// the default (libconfig is type-strict). ----
bool lookupBool(config_setting_t* sec, const char* key, bool& out){
  if(!sec) return false;
  int v; double f;
  if(config_setting_lookup_bool(sec, key, &v)){ out = (v != 0); return true; }
  if(config_setting_lookup_int(sec, key, &v)){ out = (v != 0); return true; }
  if(config_setting_lookup_float(sec, key, &f)){ out = (f != 0.0); return true; }
  return false;
}
bool lookupBool2(config_setting_t* first, config_setting_t* second, const char* key, bool& out){
  return lookupBool(first, key, out) || lookupBool(second, key, out);
}
bool lookupInt(config_setting_t* sec, const char* key, int& out){
  if(!sec) return false;
  int v; double f; int b;
  if(config_setting_lookup_int(sec, key, &v)){ out = v; return true; }
  if(config_setting_lookup_float(sec, key, &f)){ out = (int)f; return true; }
  if(config_setting_lookup_bool(sec, key, &b)){ out = b; return true; }
  return false;
}
bool lookupInt2(config_setting_t* first, config_setting_t* second, const char* key, int& out){
  return lookupInt(first, key, out) || lookupInt(second, key, out);
}
bool lookupFloat(config_setting_t* sec, const char* key, double& out){
  if(!sec) return false;
  double f; int v; int b;
  if(config_setting_lookup_float(sec, key, &f)){ out = f; return true; }
  if(config_setting_lookup_int(sec, key, &v)){ out = (double)v; return true; }
  if(config_setting_lookup_bool(sec, key, &b)){ out = (double)b; return true; }
  return false;
}
bool lookupFloat2(config_setting_t* first, config_setting_t* second, const char* key, double& out){
  return lookupFloat(first, key, out) || lookupFloat(second, key, out);
}

// ---- strings: copy into the caller's deque so members stay valid after config_destroy ----
void getStr(config_setting_t* sec, const char* key, const char*& dst, deque<string>& owned){
  if(!sec) return;
  const char* s = nullptr;
  if(config_setting_lookup_string(sec, key, &s)){ owned.emplace_back(s); dst = owned.back().c_str(); }
}
void getStr2(config_setting_t* first, config_setting_t* second, const char* key, const char*& dst, deque<string>& owned){
  if(first && config_setting_get_member(first, key) != nullptr) getStr(first, key, dst, owned);
  else getStr(second, key, dst, owned);
}

void warnUnknownKeys(config_setting_t* sec, const set<string>& known, const char* secName,
                     vector<pair<string,string>>* collect){
  if(!sec) return;
  int n = config_setting_length(sec);
  for(int i = 0; i < n; i++){
    config_setting_t* ch = config_setting_get_elem(sec, i);
    const char* nm = config_setting_name(ch);
    if(!nm) continue;
    if(collect) collect->emplace_back(secName, nm);
    if(!known.count(nm))
      fmt::println(stderr, "WARNING: unknown key '{}' in section '{}' ignored (default kept)", nm, secName);
  }
}

} // namespace

readConfig::readConfig(const char* configfile){
  config_t cfgs;
  config_init(&cfgs);
  config_t* cfg = &cfgs;
  if(!config_read_file(cfg, configfile)){
    string msg = string(config_error_file(cfg)) + ":" + to_string(config_error_line(cfg))
               + " - " + config_error_text(cfg);
    config_destroy(cfg);
    throw runtime_error(msg);
  }
  fmt::println("config file: {}", configfile);

  // InputImages is optional; missing keys leave members null instead of garbage.
  config_setting_t* InputImages = config_lookup(cfg, "InputImages");
  if(!InputImages) fmt::println(stderr, "WARNING: no 'InputImages' section — image paths unset");
  config_setting_t* defaultImages = InputImages ? config_setting_lookup(InputImages, "default") : nullptr;
  config_setting_t* pupilImages = InputImages ? config_setting_lookup(InputImages, "pupil") : nullptr;
  getStr(defaultImages, "Intensity", common.Intensity, ownedStrings);
  getStr(defaultImages, "Phase", common.Phase, ownedStrings);
  getStr(defaultImages, "restart", common.restart, ownedStrings);
  getStr(defaultImages, "Pattern", common.Pattern, ownedStrings);
  getStr(pupilImages, "Intensity", pupil.Intensity, ownedStrings);
  getStr(pupilImages, "Phase", pupil.Phase, ownedStrings);
  getStr(pupilImages, "restart", pupil.restart, ownedStrings);
  getStr(pupilImages, "Pattern", pupil.Pattern, ownedStrings);

  config_setting_t* Job = config_lookup(cfg, "Job");
#define getValbool(x,y)   lookupBool(Job, #x, x);
#define getValint(x,y)    lookupInt(Job, #x, x);
#define getValfloat(x,y)  lookupFloat(Job, #x, x);
#define getValstring(x,y) getStr(Job, #x, x, ownedStrings);
  BOOLVAR(getValbool);
  INTVAR(getValint);
  REALVAR(getValfloat);
  STRVAR(getValstring);
#undef getValbool
#undef getValint
#undef getValfloat
#undef getValstring

  // Parameters that live in the optional "cdi" config section, with a
  // backward-compatible fallback to the same keys under "Job".
  config_setting_t* Cdi = config_lookup(cfg, "cdi");
#define getCdiBool(x,y) lookupBool2(Cdi, Job, #x, x);
#define getCdiInt(x,y)  lookupInt2(Cdi, Job, #x, x);
#define getCdiVal(x,y)  lookupFloat2(Cdi, Job, #x, x);
#define getCdiStr(x,y)  getStr2(Cdi, Job, #x, x, ownedStrings);
  CDIBOOLVAR(getCdiBool);
  CDIINTVAR(getCdiInt);
  CDIREALVAR(getCdiVal);
  CDISTRVAR(getCdiStr);
#undef getCdiBool
#undef getCdiInt
#undef getCdiVal
#undef getCdiStr

  // Parameters that live in the optional "ptycho" config section, with a
  // backward-compatible fallback to the same keys under "Job".
  config_setting_t* Ptycho = config_lookup(cfg, "ptycho");
#define getPtychoBool(x,y) lookupBool2(Ptycho, Job, #x, x);
#define getPtychoInt(x,y)  lookupInt2(Ptycho, Job, #x, x);
#define getPtychoVal(x,y)  lookupFloat2(Ptycho, Job, #x, x);
#define getPtychoStr(x,y)  getStr2(Ptycho, Job, #x, x, ownedStrings);
  PTYCHOBOOLVAR(getPtychoBool);
  PTYCHOINTVAR(getPtychoInt);
  PTYCHOREALVAR(getPtychoVal);
  PTYCHOSTRVAR(getPtychoStr);
#undef getPtychoBool
#undef getPtychoInt
#undef getPtychoVal
#undef getPtychoStr

  // Shared geometry knobs (cdi.cc + ptychoRecon.cc): Job first, ptycho-section fallback.
#define getSharedBool(x,y) lookupBool2(Job, Ptycho, #x, x);
#define getSharedVal(x,y)  lookupFloat2(Job, Ptycho, #x, x);
  SHAREDBOOLVAR(getSharedBool);
  SHAREDREALVAR(getSharedVal);
#undef getSharedBool
#undef getSharedVal

  // Spectroscopy-only and holo-only knobs live under "Job" (no dedicated block yet).
#define getSpectroBool(x,y) lookupBool(Job, #x, x);
#define getSpectroInt(x,y)  lookupInt(Job, #x, x);
#define getSpectroVal(x,y)  lookupFloat(Job, #x, x);
#define getSpectroStr(x,y)  getStr(Job, #x, x, ownedStrings);
  SPECTROBOOLVAR(getSpectroBool)
  SPECTROINTVAR(getSpectroInt)
  SPECTROREALVAR(getSpectroVal)
  SPECTROSTRVAR(getSpectroStr)
#undef getSpectroBool
#undef getSpectroInt
#undef getSpectroVal
#undef getSpectroStr
#define getHoloBool(x,y) lookupBool(Job, #x, x);
#define getHoloVal(x,y)  lookupFloat(Job, #x, x);
  HOLOBOOLVAR(getHoloBool)
  HOLOREALVAR(getHoloVal)
#undef getHoloBool
#undef getHoloVal

  // Warn about keys the parser does not know, so typos surface instead of
  // silently keeping defaults.
  set<string> jobKeys, ptychoKeys;
#define COLLECT(x,y) jobKeys.insert(#x);
  BOOLVAR(COLLECT) INTVAR(COLLECT) REALVAR(COLLECT) STRVAR(COLLECT)
  CDIBOOLVAR(COLLECT) CDIINTVAR(COLLECT) CDIREALVAR(COLLECT) CDISTRVAR(COLLECT)
  PTYCHOBOOLVAR(COLLECT) PTYCHOINTVAR(COLLECT) PTYCHOREALVAR(COLLECT) PTYCHOSTRVAR(COLLECT)
  SPECTROBOOLVAR(COLLECT) SPECTROINTVAR(COLLECT) SPECTROREALVAR(COLLECT) SPECTROSTRVAR(COLLECT)
  HOLOBOOLVAR(COLLECT) HOLOREALVAR(COLLECT)
#undef COLLECT
#define COLLECTP(x,y) ptychoKeys.insert(#x);
  PTYCHOBOOLVAR(COLLECTP) PTYCHOINTVAR(COLLECTP) PTYCHOREALVAR(COLLECTP) PTYCHOSTRVAR(COLLECTP)
#undef COLLECTP
#define COLLECTS(x,y) jobKeys.insert(#x); ptychoKeys.insert(#x);
  SHAREDBOOLVAR(COLLECTS) SHAREDREALVAR(COLLECTS)
#undef COLLECTS
  set<string> cdiKeys;
#define COLLECTC(x,y) cdiKeys.insert(#x);
  CDIBOOLVAR(COLLECTC) CDIINTVAR(COLLECTC) CDIREALVAR(COLLECTC) CDISTRVAR(COLLECTC)
#undef COLLECTC
  warnUnknownKeys(Job, jobKeys, "Job", &rawKeys);
  warnUnknownKeys(Cdi, cdiKeys, "cdi", &rawKeys);
  warnUnknownKeys(Ptycho, ptychoKeys, "ptycho", &rawKeys);

  config_destroy(cfg);  // members point into ownedStrings now — valid for the object's lifetime
}

void readConfig::warnOutOfScope(JobScope scope){
  unsigned char s = (unsigned char)scope;
  if(!s) return;
  vector<string> out;
  for(auto& kv : rawKeys){
    // Ownership is the block a key was written in: keys under another family's
    // block are not read by this job type. Keys under "Job" are common — every
    // job reads them (directly or via fallback), so they are never flagged.
    const string& sec = kv.first;
    bool foreign = (sec == "cdi" && !(s & ScopeCDI)) || (sec == "ptycho" && !(s & ScopePtycho));
    if(foreign) out.push_back(kv.second + " [" + sec + "]");
  }
  if(out.empty()) return;
  string joined;
  for(auto& o : out){ if(!joined.empty()) joined += ", "; joined += o; }
  fmt::println(stderr, "WARNING: {} key(s) in this config are not used by this job type — ignored: {}",
               (int)out.size(), joined);
}

void readConfig::print(JobScope scope){
  const unsigned char s = (unsigned char)scope;
fmt::print("common Intensity={}\n", common.Intensity ? common.Intensity : "(unset)");
fmt::print("common Phase={}\n", common.Phase ? common.Phase : "(unset)");
fmt::print("common restart={}\n", common.restart ? common.restart : "(unset)");
fmt::print("common Pattern={}\n", common.Pattern ? common.Pattern : "(unset)");
fmt::print("pupil Intensity={}\n", pupil.Intensity ? pupil.Intensity : "(unset)");
fmt::print("pupil Phase={}\n", pupil.Phase ? pupil.Phase : "(unset)");
fmt::print("pupil restart={}\n", pupil.restart ? pupil.restart : "(unset)");
fmt::print("pupil Pattern={}\n", pupil.Pattern ? pupil.Pattern : "(unset)");

#define PRINTBOOL(x, y) fmt::print("Job: bool: {} = {}  (default = {})\n", #x, x, y);
#define PRINTINT(x, y) fmt::print("Job: int: {} = {}  (default = {})\n", #x, x, y);
#define PRINTREAL(x, y) fmt::print("Job: float: {} = {}  (default = {})\n", #x, x, y);
#define PRINTSTR(x, y) fmt::print("Job: string: {} = {}  (default = {})\n", #x, x, y);
#define PRINTCDIBOOL(x, y) fmt::print("cdi: bool: {} = {}  (default = {})\n", #x, x, y);
#define PRINTCDIINT(x, y) fmt::print("cdi: int: {} = {}  (default = {})\n", #x, x, y);
#define PRINTCDIREAL(x, y) fmt::print("cdi: float: {} = {}  (default = {})\n", #x, x, y);
#define PRINTCDISTR(x, y) fmt::print("cdi: string: {} = {}  (default = {})\n", #x, x, y);
#define PRINTPTYCHOBOOL(x, y) fmt::print("ptycho: bool: {} = {}  (default = {})\n", #x, x, y);
#define PRINTPTYCHOINT(x, y) fmt::print("ptycho: int: {} = {}  (default = {})\n", #x, x, y);
#define PRINTPTYCHOREAL(x, y) fmt::print("ptycho: float: {} = {}  (default = {})\n", #x, x, y);
#define PRINTPTYCHOSTR(x, y) fmt::print("ptycho: string: {} = {}  (default = {})\n", #x, x, y);
#define PRINTSPECTROBOOL(x, y) fmt::print("spectro: bool: {} = {}  (default = {})\n", #x, x, y);
#define PRINTSPECTROINT(x, y) fmt::print("spectro: int: {} = {}  (default = {})\n", #x, x, y);
#define PRINTSPECTROREAL(x, y) fmt::print("spectro: float: {} = {}  (default = {})\n", #x, x, y);
#define PRINTSPECTROSTR(x, y) fmt::print("spectro: string: {} = {}  (default = {})\n", #x, x, y);
#define PRINTHOLOBOOL(x, y) fmt::print("holo: bool: {} = {}  (default = {})\n", #x, x, y);
#define PRINTHOLOREAL(x, y) fmt::print("holo: float: {} = {}  (default = {})\n", #x, x, y);

  // Job block (common keys) + shared geometry knobs: every job reads them.
  BOOLVAR(PRINTBOOL)
    SHAREDBOOLVAR(PRINTBOOL)
    INTVAR(PRINTINT)
    REALVAR(PRINTREAL)
    SHAREDREALVAR(PRINTREAL)
    STRVAR(PRINTSTR)
  if(s == 0 || (s & ScopeCDI)){
    CDIBOOLVAR(PRINTCDIBOOL)
    CDIINTVAR(PRINTCDIINT)
    CDIREALVAR(PRINTCDIREAL)
    CDISTRVAR(PRINTCDISTR)
  }
  if(s == 0 || (s & ScopePtycho)){
    PTYCHOBOOLVAR(PRINTPTYCHOBOOL)
    PTYCHOINTVAR(PRINTPTYCHOINT)
    PTYCHOREALVAR(PRINTPTYCHOREAL)
    PTYCHOSTRVAR(PRINTPTYCHOSTR)
  }
  if(s == 0 || (s & ScopeSpectro)){
    SPECTROBOOLVAR(PRINTSPECTROBOOL)
    SPECTROINTVAR(PRINTSPECTROINT)
    SPECTROREALVAR(PRINTSPECTROREAL)
    SPECTROSTRVAR(PRINTSPECTROSTR)
  }
  if(s == 0 || (s & ScopeHolo)){
    HOLOBOOLVAR(PRINTHOLOBOOL)
    HOLOREALVAR(PRINTHOLOREAL)
  }
}

namespace {

struct AlgoTok { enum Kind { Num, Name, LParen, RParen, Sep }; Kind kind; int num = 0; string name; };

vector<AlgoTok> tokenizeAlgo(const string& f){
  vector<AlgoTok> toks;
  size_t i = 0;
  while(i < f.size()){
    char c = f[i];
    if(c == ' ' || c == '\t'){ i++; continue; }
    if(c == '('){ toks.push_back({AlgoTok::LParen, 0, ""}); i++; continue; }
    if(c == ')'){ toks.push_back({AlgoTok::RParen, 0, ""}); i++; continue; }
    if(c == '*' || c == '+'){ toks.push_back({AlgoTok::Sep, 0, ""}); i++; continue; }
    if(isdigit((unsigned char)c)){
      int n = 0;
      while(i < f.size() && isdigit((unsigned char)f[i])){ n = n * 10 + (f[i] - '0'); i++; }
      toks.push_back({AlgoTok::Num, n, ""});
      continue;
    }
    if(isalpha((unsigned char)c)){
      size_t j = i;
      while(j < f.size() && (isalnum((unsigned char)f[j]) || f[j] == '_')) j++;
      toks.push_back({AlgoTok::Name, 0, f.substr(i, j - i)});
      i = j;
      continue;
    }
    throw invalid_argument(fmt::format("unexpected character '{}' in algorithm formula \"{}\"", c, f));
  }
  return toks;
}

const map<string, Algorithm>& algoByName(){
  static const map<string, Algorithm> m = {
    {"RAAR", RAAR}, {"ER", ER}, {"POSER", POSER}, {"HIO", HIO}, {"POSHIO", POSHIO},
    {"FHIO", FHIO}, {"shrinkWrap", shrinkWrap}, {"TV", TV},
    {"XCORRELATION", XCORRELATION}, {"KKT", KKT},
  };
  return m;
}

string validAlgoNames(){
  string s;
  for(auto& kv : algoByName()){ if(!s.empty()) s += ", "; s += kv.first; }
  return s;
}

} // namespace

AlgoParser::AlgoParser(std::vector<Entry> entries){
  sched = std::move(entries);
  cur = 0;
  remain = sched.empty() ? 0 : sched[0].count;
}

AlgoParser::AlgoParser(const char* formula){
  const string f = formula ? formula : "";
  auto toks = tokenizeAlgo(f);
  size_t i = 0;

  // schedule := (count, name | '(' schedule ')')*, with '*'/'+' as separators —
  // same flat semantics as before: a group replays its whole sub-schedule `count` times.
  function<vector<AlgoParser::Entry>(bool)> parseSeq = [&](bool inside) -> vector<AlgoParser::Entry> {
    vector<AlgoParser::Entry> seq;
    for(;;){
      while(i < toks.size() && toks[i].kind == AlgoTok::Sep) i++;
      if(i >= toks.size()){
        if(inside) throw invalid_argument(fmt::format("missing ')' in algorithm formula \"{}\"", f));
        break;
      }
      if(toks[i].kind == AlgoTok::RParen){
        if(!inside) throw invalid_argument(fmt::format("unexpected ')' in algorithm formula \"{}\"", f));
        i++;
        break;
      }
      if(toks[i].kind != AlgoTok::Num)
        throw invalid_argument(fmt::format("expected iteration count before '{}' in algorithm formula \"{}\"",
            toks[i].kind == AlgoTok::Name ? toks[i].name : string("?"), f));
      int n = toks[i++].num;
      while(i < toks.size() && toks[i].kind == AlgoTok::Sep) i++;
      if(i >= toks.size()) throw invalid_argument(fmt::format("expected algorithm name after count {} in \"{}\"", n, f));
      Entry e; e.count = n;
      if(toks[i].kind == AlgoTok::LParen){
        i++;
        auto sub = parseSeq(true);
        if(sub.empty()) throw invalid_argument(fmt::format("empty algorithm group '()' in \"{}\"", f));
        unique_ptr<AlgoParser> child(new AlgoParser(std::move(sub)));  // direct new: private ctor accessible here, not via make_unique's std context
        e.child = child.get();
        owned.push_back(std::move(child));
      } else if(toks[i].kind == AlgoTok::Name){
        auto it = algoByName().find(toks[i].name);
        if(it == algoByName().end())
          throw invalid_argument(fmt::format("unknown algorithm '{}' in \"{}\" (valid: {})", toks[i].name, f, validAlgoNames()));
        e.algo = it->second;
        i++;
      } else {
        throw invalid_argument(fmt::format("expected an algorithm name or '(' after count {} in \"{}\"", n, f));
      }
      seq.push_back(std::move(e));
    }
    return seq;
  };

  sched = parseSeq(false);
  if(sched.empty()) throw invalid_argument(fmt::format("empty algorithm formula \"{}\"", f));
  restart();
}

void AlgoParser::restart(){
  cur = 0;
  remain = sched.empty() ? 0 : sched[0].count;
  for(auto& p : owned) p->restart();
}

int AlgoParser::next(){
  if(sched.empty()) return -1;
  if(remain == 0){
    if(cur == sched.size() - 1) return -1;  // end of the algorithm
    remain = sched[++cur].count;
  }
  Entry& e = sched[cur];
  if(e.child){
    int r = e.child->next();
    if(r == -1){
      remain--;
      e.child->restart();
      return next();
    }
    return r;
  }
  remain--;
  return (int)e.algo;
}
// eof
