// proton_tracker.cpp
//
// Tracking relativistico di un bunch di protoni in una mappa di campo
// esportata da CST (formato: x[um] y[um] z[um] ExRe ExIm EyRe EyIm EzRe EzIm, V/m).
//
// Il campo e' un fasore complesso a singola frequenza (tipico export
// frequency-domain/eigenmode di CST). Il campo reale nel tempo viene
// ricostruito come:
//     E(x,y,z,t) = Re[E_complex(x,y,z) * exp(j*omega*t)]
// che, a seconda della convenzione di fase usata da CST in fase di export, e':
//     PLUS_JWT  : E(t) = Re*cos(wt) - Im*sin(wt)
//     MINUS_JWT : E(t) = Re*cos(wt) + Im*sin(wt)
// Verificare quale sia corretta per il proprio export (vedi commento in Params).
//
// Solo il campo E e' disponibile: il campo B non e' incluso in questo export,
// quindi la spinta e' puramente elettrica (assunzione valida per molte
// strutture DLA in cui B e' trascurabile sull'asse, altrimenti va aggiunto
// un secondo file di campo B con la stessa griglia).
//
// La griglia coperta dal file e' una singola cella/periodo della struttura:
// per simulare un canale lungo N periodi il campo viene ripetuto
// periodicamente lungo z (tiling), assumendo che la fase del campo si
// mantenga costante da cella a cella (approssimazione standing-wave/eigenmode;
// se la struttura e' invece una traveling-wave va aggiunto uno sfasamento
// costante tra celle successive, vedi CELL_PHASE_ADVANCE_RAD).
//
// Compilazione:
//   g++ -O3 -std=c++17 -o proton_tracker proton_tracker.cpp
// Esecuzione:
//   ./proton_tracker Campo.txt output.csv
//
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

// ----------------------------- Costanti fisiche -----------------------------
static constexpr double C_LIGHT   = 299792458.0;          // m/s
static constexpr double Q_PROTON  = 1.602176634e-19;      // C
static constexpr double M_PROTON  = 1.67262192369e-27;    // kg
static constexpr double MC2_PROTON_MEV = 938.27208816;    // MeV
static constexpr double PI        = 3.14159265358979323846;

// ------------------------------ Parametri utente -----------------------------
struct Params {
    // --- Campo elettromagnetico ---
    int    n = 3;           // ordine armonico spaziale usato nel sincronismo
    double lambda0_um   = 10.0;   // *** DA IMPOSTARE ***: lunghezza d'onda del driver [um].
                                    // Per un DLA a protoni la condizione di sincronismo e'
                                    // Periodo_struttura = beta_proton * lambda0. Con beta << 1
                                    // (protoni non ultra-relativistici) spesso servono driver
                                    // THz/lontano-infrarosso (decine-centinaia di um), non
                                    // il vicino-IR tipico dei DLA per elettroni.
    double field_scale  = 5.0e9;   // *** CALIBRAZIONE ***: il campo esportato da CST e' normalizzato
                                    // all'eccitazione di riferimento (qui: 1 V/m). Il campo reale del
                                    // tuo laser e' 5 GV/m -> fattore = 5e9 / 1 = 5e9.
                                    // Se cambi la sorgente/potenza in CST, ricalcola questo fattore
                                    // come E_reale_target / E_riferimento_usato_in_CST.
    bool   use_plus_jwt = true;    // true: E(t)=Re*cos(wt)-Im*sin(wt); false: Re*cos(wt)+Im*sin(wt)
    double field_phase0_rad = 0.0; // fase globale addizionale del campo a t=0

    // --- Geometria/periodicita' della struttura ---
    double period_um = 0.0;        // 0 -> usa automaticamente l'estensione in z della griglia letta
    int    n_periods = 150;         // numero di celle da concatenare lungo z
    double cell_phase_advance_rad = 0.0; // sfasamento tra celle successive (0 = standing wave/eigenmode)

    // --- Bunch di protoni ---
    int    n_particles   = 500;
    double KE0_MeV        = 0.1;   // energia cinetica iniziale
    double dKE_rms_MeV    = 0.0;  // sparpagliamento energia (rms)
    double sigma_x_um     = 0.01;  // sigma trasversale x
    double sigma_y_um     = 0.01;  // sigma trasversale y
    double bunch_len_fs   = 2.0;   // lunghezza bunch (rms, fs) -> spread di fase iniziale
    double z_start_um     = 0.0;   // posizione iniziale (relativa all'inizio della prima cella)

    // --- Aperture / perdita particelle ---
    double aperture_x_um = 0.0;    // 0 -> usa meta' larghezza griglia
    double aperture_y_um = 0.0;    // 0 -> usa meta' larghezza griglia

    // --- Integrazione ---
    int steps_per_cycle = 1000;     // passi RK4 per ciclo ottico/THz

    unsigned int seed = 1245;
};

// ------------------------------- Griglia di campo -----------------------------
struct FieldGrid {
    int nx=0, ny=0, nz=0;
    double x0,y0,z0, dx,dy,dz; // um
    std::vector<double> ExRe, ExIm, EyRe, EyIm, EzRe, EzIm;

    inline size_t idx(int ix,int iy,int iz) const {
        return (static_cast<size_t>(iz)*ny + iy)*nx + ix;
    }

    bool inDomainXY(double x_um, double y_um) const {
        return x_um >= x0 && x_um <= x0+dx*(nx-1) &&
               y_um >= y0 && y_um <= y0+dy*(ny-1);
    }

    double zmin() const { return z0; }
    double zmax() const { return z0 + dz*(nz-1); }

    // interpolazione trilineare -> componenti Re/Im nel punto (x,y,z) [um]
    bool interp(double x_um,double y_um,double z_um,
                double &exr,double &exi,double &eyr,double &eyi,double &ezr,double &ezi) const {
        if (!inDomainXY(x_um,y_um)) return false;
        if (z_um < z0 || z_um > z0+dz*(nz-1)) return false;

        double fx = (x_um-x0)/dx, fy=(y_um-y0)/dy, fz=(z_um-z0)/dz;
        int ix = std::min(nx-2, std::max(0,(int)std::floor(fx)));
        int iy = std::min(ny-2, std::max(0,(int)std::floor(fy)));
        int iz = std::min(nz-2, std::max(0,(int)std::floor(fz)));
        double tx = fx-ix, ty = fy-iy, tz = fz-iz;

        auto lerp3 = [&](const std::vector<double>&F)->double{
            double c000=F[idx(ix,iy,iz)],     c100=F[idx(ix+1,iy,iz)];
            double c010=F[idx(ix,iy+1,iz)],   c110=F[idx(ix+1,iy+1,iz)];
            double c001=F[idx(ix,iy,iz+1)],   c101=F[idx(ix+1,iy,iz+1)];
            double c011=F[idx(ix,iy+1,iz+1)], c111=F[idx(ix+1,iy+1,iz+1)];
            double c00 = c000*(1-tx)+c100*tx;
            double c10 = c010*(1-tx)+c110*tx;
            double c01 = c001*(1-tx)+c101*tx;
            double c11 = c011*(1-tx)+c111*tx;
            double c0 = c00*(1-ty)+c10*ty;
            double c1 = c01*(1-ty)+c11*ty;
            return c0*(1-tz)+c1*tz;
        };
        exr=lerp3(ExRe); exi=lerp3(ExIm);
        eyr=lerp3(EyRe); eyi=lerp3(EyIm);
        ezr=lerp3(EzRe); ezi=lerp3(EzIm);
        return true;
    }
};

static long long roundKey(double v){ return llround(v*1e6); } // chiave per set univoci (precisione 1e-6 um)

FieldGrid loadField(const std::string &path){
    std::ifstream fin(path);
    if(!fin) { throw std::runtime_error("Impossibile aprire "+path); }

    std::string line;
    std::getline(fin,line); // header colonne
    std::getline(fin,line); // riga di trattini

    std::vector<double> X,Y,Z,ExRe,ExIm,EyRe,EyIm,EzRe,EzIm;
    X.reserve(300000); Y.reserve(300000); Z.reserve(300000);
    ExRe.reserve(300000); ExIm.reserve(300000);
    EyRe.reserve(300000); EyIm.reserve(300000);
    EzRe.reserve(300000); EzIm.reserve(300000);

    double x,y,z,a,b,c,d,e,f;
    while (fin >> x >> y >> z >> a >> b >> c >> d >> e >> f) {
        X.push_back(x); Y.push_back(y); Z.push_back(z);
        ExRe.push_back(a); ExIm.push_back(b);
        EyRe.push_back(c); EyIm.push_back(d);
        EzRe.push_back(e); EzIm.push_back(f);
    }
    if (X.empty()) throw std::runtime_error("Nessun dato letto da "+path);

    std::set<long long> ux,uy,uz;
    for(double v: X) ux.insert(roundKey(v));
    for(double v: Y) uy.insert(roundKey(v));
    for(double v: Z) uz.insert(roundKey(v));

    FieldGrid g;
    g.nx=(int)ux.size(); g.ny=(int)uy.size(); g.nz=(int)uz.size();
    g.x0 = *ux.begin()/1e6; g.y0 = *uy.begin()/1e6; g.z0 = *uz.begin()/1e6;
    double xmax = *ux.rbegin()/1e6, ymax=*uy.rbegin()/1e6, zmax=*uz.rbegin()/1e6;
    g.dx = (g.nx>1) ? (xmax-g.x0)/(g.nx-1) : 1.0;
    g.dy = (g.ny>1) ? (ymax-g.y0)/(g.ny-1) : 1.0;
    g.dz = (g.nz>1) ? (zmax-g.z0)/(g.nz-1) : 1.0;

    size_t N = (size_t)g.nx*g.ny*g.nz;
    g.ExRe.assign(N,0.0); g.ExIm.assign(N,0.0);
    g.EyRe.assign(N,0.0); g.EyIm.assign(N,0.0);
    g.EzRe.assign(N,0.0); g.EzIm.assign(N,0.0);

    for (size_t k=0;k<X.size();++k){
        int ix = (int)llround((X[k]-g.x0)/g.dx);
        int iy = (int)llround((Y[k]-g.y0)/g.dy);
        int iz = (int)llround((Z[k]-g.z0)/g.dz);
        ix = std::min(std::max(ix,0), g.nx-1);
        iy = std::min(std::max(iy,0), g.ny-1);
        iz = std::min(std::max(iz,0), g.nz-1);
        size_t id = g.idx(ix,iy,iz);
        g.ExRe[id]=ExRe[k]; g.ExIm[id]=ExIm[k];
        g.EyRe[id]=EyRe[k]; g.EyIm[id]=EyIm[k];
        g.EzRe[id]=EzRe[k]; g.EzIm[id]=EzIm[k];
    }

    std::cerr << "Griglia caricata: nx="<<g.nx<<" ny="<<g.ny<<" nz="<<g.nz
              << "  x:["<<g.x0<<","<<xmax<<"]um  y:["<<g.y0<<","<<ymax<<"]um  z:["<<g.z0<<","<<zmax<<"]um\n";
    return g;
}

// ------------------------------- Particella ------------------------------
struct Particle {
    double x,y,z;      // m
    double px,py,pz;   // kg m/s
    double t0;          // offset temporale iniziale (fase del bunch), s
    bool alive = true;
    double KE_initial_MeV = 0.0;
};

inline double gammaFromP(double px,double py,double pz){
    double p2 = px*px+py*py+pz*pz;
    return std::sqrt(1.0 + p2/(M_PROTON*M_PROTON*C_LIGHT*C_LIGHT));
}

inline double KE_MeV(double px,double py,double pz){
    double g = gammaFromP(px,py,pz);
    return (g-1.0)*MC2_PROTON_MEV;
}

// Restituisce il campo reale E(x,y,z,t) in V/m, gestendo il tiling periodico lungo z
// e le celle "fuori dominio trasversale" (particella persa -> campo nullo, verra' comunque
// marcata come persa dal chiamante controllando l'aperture).
bool fieldAt(const FieldGrid &g, const Params &P, double x_m,double y_m,double z_m,double t_s,
             double &Ex,double &Ey,double &Ez){
    double x_um = x_m*1e6, y_um = y_m*1e6;
    double period_um = (P.period_um>0)? P.period_um : (g.zmax()-g.zmin());
    if (period_um<=0) return false;

    double z_um = z_m*1e6;
    // indice di cella e coordinata locale dentro la cella [z0, z0+period]
    double rel = z_um - g.z0;
    long long cellN = (long long)std::floor(rel/period_um);
    double z_local = g.z0 + (rel - cellN*period_um);

    double exr,exi,eyr,eyi,ezr,ezi;
    if (!g.interp(x_um,y_um,z_local,exr,exi,eyr,eyi,ezr,ezi)) return false;

    double omega = 2.0*PI*C_LIGHT/(P.lambda0_um*1e-6);
    double phase = omega*t_s + P.field_phase0_rad + cellN*P.cell_phase_advance_rad;
    double cw = std::cos(phase), sw = std::sin(phase);

    if (P.use_plus_jwt) {
        Ex = exr*cw - exi*sw;  Ey = eyr*cw - eyi*sw;  Ez = ezr*cw - ezi*sw;
    } else {
        Ex = exr*cw + exi*sw;  Ey = eyr*cw + eyi*sw;  Ez = ezr*cw + ezi*sw;
    }
    Ex *= P.field_scale; Ey *= P.field_scale; Ez *= P.field_scale;
    return true;
}

struct State { double x,y,z,px,py,pz; };

State derivative(const FieldGrid &g, const Params &P, const State &s, double t, bool &outOfBounds){
    double gam = gammaFromP(s.px,s.py,s.pz);
    double vx = s.px/(gam*M_PROTON), vy = s.py/(gam*M_PROTON), vz = s.pz/(gam*M_PROTON);
    double Ex=0,Ey=0,Ez=0;
    bool ok = fieldAt(g,P,s.x,s.y,s.z,t,Ex,Ey,Ez);
    outOfBounds = !ok;
    State d;
    d.x=vx; d.y=vy; d.z=vz;
    d.px = Q_PROTON*Ex; d.py = Q_PROTON*Ey; d.pz = Q_PROTON*Ez;
    return d;
}

State rk4Step(const FieldGrid &g, const Params &P, const State &s, double t, double dt, bool &lost){
    bool oob=false;
    State k1 = derivative(g,P,s,t,oob); if(oob){lost=true; return s;}
    State s2{ s.x+0.5*dt*k1.x, s.y+0.5*dt*k1.y, s.z+0.5*dt*k1.z,
              s.px+0.5*dt*k1.px, s.py+0.5*dt*k1.py, s.pz+0.5*dt*k1.pz };
    State k2 = derivative(g,P,s2,t+0.5*dt,oob); if(oob){lost=true; return s;}
    State s3{ s.x+0.5*dt*k2.x, s.y+0.5*dt*k2.y, s.z+0.5*dt*k2.z,
              s.px+0.5*dt*k2.px, s.py+0.5*dt*k2.py, s.pz+0.5*dt*k2.pz };
    State k3 = derivative(g,P,s3,t+0.5*dt,oob); if(oob){lost=true; return s;}
    State s4{ s.x+dt*k3.x, s.y+dt*k3.y, s.z+dt*k3.z,
              s.px+dt*k3.px, s.py+dt*k3.py, s.pz+dt*k3.pz };
    State k4 = derivative(g,P,s4,t+dt,oob); if(oob){lost=true; return s;}

    State out;
    out.x = s.x + dt/6.0*(k1.x+2*k2.x+2*k3.x+k4.x);
    out.y = s.y + dt/6.0*(k1.y+2*k2.y+2*k3.y+k4.y);
    out.z = s.z + dt/6.0*(k1.z+2*k2.z+2*k3.z+k4.z);
    out.px = s.px + dt/6.0*(k1.px+2*k2.px+2*k3.px+k4.px);
    out.py = s.py + dt/6.0*(k1.py+2*k2.py+2*k3.py+k4.py);
    out.pz = s.pz + dt/6.0*(k1.pz+2*k2.pz+2*k3.pz+k4.pz);
    lost=false;
    return out;
}

int main(int argc, char** argv){
    Params P; // <-- modifica qui i parametri fisici, oppure esponili da CLI a piacere

    std::string fieldFile = (argc>1)? argv[1] : "Campo.txt";
    std::string outFile   = (argc>2)? argv[2] : "output.csv";

    if (P.lambda0_um <= 0.0) {
        throw std::runtime_error("lambda0_um deve essere > 0");
    }
    if (P.steps_per_cycle <= 0) {
        throw std::runtime_error("steps_per_cycle deve essere > 0");
    }
    if (P.field_scale <= 0.0) {
        throw std::runtime_error("field_scale deve essere > 0");
    }
    if (P.n <= 0) {
        throw std::runtime_error("n deve essere > 0");
    }

    FieldGrid g = loadField(fieldFile);

    double period_um = (P.period_um>0)? P.period_um : (g.zmax()-g.zmin());
    double apx = (P.aperture_x_um>0)? P.aperture_x_um : (g.dx*(g.nx-1)/2.0);
    double apy = (P.aperture_y_um>0)? P.aperture_y_um : (g.dy*(g.ny-1)/2.0);
    double z_end_um = g.z0 + P.n_periods*period_um;

    double T_cycle = P.lambda0_um*1e-6/C_LIGHT; // periodo temporale del driver [s]
    double dt_cycle = T_cycle/P.steps_per_cycle;
    double KE_ref = std::max(0.001, P.KE0_MeV);
    double gamma_ref = 1.0 + KE_ref/MC2_PROTON_MEV;
    double beta_ref = std::sqrt(1.0 - 1.0/(gamma_ref*gamma_ref));
    double v_ref = beta_ref*C_LIGHT;
    double min_grid_step_um = std::min({g.dx, g.dy, g.dz, period_um});
    double dt_space = (min_grid_step_um*1e-6) / (20.0*std::max(v_ref, 1.0));
    double dt = std::min(dt_cycle, dt_space);

    std::cerr << "Passo temporale: ciclo=" << dt_cycle << " s, spazio=" << dt_space
              << " s, usato=" << dt << " s\n";
    if (std::abs(dt - dt_cycle) / dt_cycle > 1e-12) {
        std::cerr << "Nota: dt ridotto per rispettare la risoluzione spaziale della griglia\n";
    }

    double sync_period_um = static_cast<double>(P.n) * beta_ref * P.lambda0_um;
    std::cerr << "Beta iniziale stimato = " << beta_ref
              << ", periodo sincronismo beta*lambda = " << sync_period_um << " um\n";
    if (period_um > 0.0) {
        double mismatch = std::abs(period_um - sync_period_um) / period_um;
        if (mismatch > 0.2) {
            std::cerr << "Attenzione: il periodo della struttura differisce dal sincronismo iniziale di oltre il 20%\n";
        }
    }

    std::mt19937 rng(P.seed);
    std::normal_distribution<double> nd(0.0,1.0);

    std::vector<Particle> parts(P.n_particles);
    for (auto &pt : parts){
        double x_um = nd(rng)*P.sigma_x_um;
        double y_um = nd(rng)*P.sigma_y_um;
        double KE = std::max(0.001, P.KE0_MeV + nd(rng)*P.dKE_rms_MeV);
        double gam0 = 1.0 + KE/MC2_PROTON_MEV;
        double beta0 = std::sqrt(1.0-1.0/(gam0*gam0));
        double p0 = gam0*M_PROTON*beta0*C_LIGHT;

        pt.x = x_um*1e-6; pt.y = y_um*1e-6; pt.z = (g.z0+P.z_start_um)*1e-6;
        pt.px=0; pt.py=0; pt.pz = p0;
        pt.t0 = nd(rng)*(P.bunch_len_fs*1e-15);
        pt.KE_initial_MeV = KE;
    }

    std::ofstream fout(outFile);
    fout << "id,x0_um,y0_um,phase0_fs,KE0_MeV,status,z_final_um,steps,KE_final_MeV,gain_MeV\n";

    int id=0;
    for (auto &pt : parts){
        State s{pt.x,pt.y,pt.z,pt.px,pt.py,pt.pz};
        double t = pt.t0;
        long steps=0;
        bool lost=false;
        while (s.z*1e6 < z_end_um) {
            State ns = rk4Step(g,P,s,t,dt,lost);
            if (lost) break;
            if (std::abs(ns.x*1e6) > apx || std::abs(ns.y*1e6) > apy) { s=ns; lost=true; break; }
            s = ns; t += dt; steps++;
            if (steps > 2000000) { lost=true; break; } // safety cutoff
        }
        double KEf = KE_MeV(s.px,s.py,s.pz);
        fout << id << "," << pt.x*1e6 << "," << pt.y*1e6 << "," << pt.t0*1e15 << ","
             << pt.KE_initial_MeV << "," << (lost? "lost":"ok") << ","
             << s.z*1e6 << "," << steps << "," << KEf << "," << (KEf-pt.KE_initial_MeV) << "\n";
        id++;
    }
    fout.close();
    std::cerr << "Fatto. Risultati in " << outFile << "\n";
    return 0;
}