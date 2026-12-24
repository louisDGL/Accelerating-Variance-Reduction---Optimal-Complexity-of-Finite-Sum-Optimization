/* Independent sequential dual coordinate ascent (auditor audit_pub). CSR data. No code shared with _bp_dcd*.py.
   Multinomial: W = (1/lam) sum_i (onehot(y_i) - P_i) x_i^T / n ; exact block solve by the scalar equation
   sum_k p_k(tau) = 1 with log p_k + c p_k = u_k - tau, c = |x_i|^2/(lam n), u = logits without row i's own term + c e_y. */
#include <math.h>
#include <stdlib.h>
/* p>0 solving log p + c p = r  (Newton on q = log p: q + c e^q = r, convex increasing) */
static double solvep(double r,double c){
  double q = (r<0)? r : (c>1e-12 ? log((r+1e-300)/c + 1e-300) : r);
  if(q>r) q=r;
  for(int k=0;k<200;k++){ double e=c*exp(q); double f=q+e-r; double s=f/(1+e); q-=s; if(fabs(s)<1e-15*(1+fabs(q))) break; }
  return exp(q);
}
/* one pass over perm[from..to) ; P: n x K dual (probabilities), W: K x d */
long mdca(long from,long to,const long*perm,long n,int K,long d,const long*ptr,const int*col,const double*val,
          const int*y,const double*sq,double lam,double*P,double*W){
  double *u=malloc(sizeof(double)*K),*pn=malloc(sizeof(double)*K); long it=0;
  for(long s=from;s<to;s++){ long i=perm[s]; double c=sq[i]/(lam*n);
    double*Pi=P+i*K; double um=-1e300;
    for(int k=0;k<K;k++){ double t=0; const double*w=W+k*d; for(long j=ptr[i];j<ptr[i+1];j++) t+=w[col[j]]*val[j];
      u[k]=t - c*((k==y[i])-Pi[k]) + c*(k==y[i]); if(u[k]>um) um=u[k]; }
    /* f(tau) = sum p_k(tau) - 1 decreasing, convex. bracket then safeguarded Newton */
    double hi=um+log((double)K)+1, lo=um-c-1; /* p<=1 at tau>=um-c ; at tau = um-c, max p =1 => f>=0 */
    double tau=um-c; 
    for(int k2=0;k2<200;k2++){ double S=0,dS=0; for(int k=0;k<K;k++){ pn[k]=solvep(u[k]-tau,c); S+=pn[k]; dS-=pn[k]/(1+c*pn[k]); }
      it++; double f=S-1; if(f>0) lo=tau; else hi=tau; if(fabs(f)<1e-14) break;
      double tn=tau-f/dS; if(!(tn>lo&&tn<hi)) tn=0.5*(lo+hi); if(fabs(tn-tau)<1e-15*(1+fabs(tau))) {tau=tn;break;} tau=tn; }
    for(int k=0;k<K;k++){ double dl=(Pi[k]-pn[k])/(lam*n); if(dl!=0){ double*w=W+k*d; for(long j=ptr[i];j<ptr[i+1];j++) w[col[j]]+=dl*val[j]; } Pi[k]=pn[k]; }
  }
  free(u);free(pn); return it; }
