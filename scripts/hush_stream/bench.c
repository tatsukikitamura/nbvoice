/* Streaming benchmark of Hush (libweya_nc), mirroring nbvoice-enhance --bench:
 * same pseudo-noise input, 50 warm-up frames, reset, then time each 10 ms frame. */
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <time.h>
#include "weya_nc.h"
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static int cmp(const void*a,const void*b){double x=*(double*)a,y=*(double*)b;return x<y?-1:x>y;}
int main(int argc,char**argv){
  if(argc<4){fprintf(stderr,"usage: bench model.tar.gz input_sr seconds\n");return 1;}
  size_t sr=atoi(argv[2]); double sec=atof(argv[3]);
  double t0=now();
  WeyaModel*m=weya_nc_model_load_from_path(argv[1]); if(!m){fprintf(stderr,"load failed\n");return 1;}
  WeyaSession*s=weya_nc_session_create(m,sr,100.0f); if(!s){fprintf(stderr,"session failed\n");return 1;}
  double load_ms=(now()-t0)*1e3;
  size_t hop=weya_nc_get_frame_length(s), n=(size_t)(sec*sr)/hop*hop, nf=n/hop;
  float*x=malloc(n*sizeof(float)); float*out=malloc(hop*sizeof(float)); uint32_t st=1;
  for(size_t i=0;i<n;i++){st=st*1664525u+1013904223u; x[i]=((float)(st>>8)/(float)(1u<<24)-0.5f)*0.1f;}
  for(size_t f=0;f<50&&f<nf;f++) weya_nc_process_frame(s,x+f*hop,out);
  weya_nc_reset(s);
  double*ts=malloc(nf*sizeof(double)), tot=0;
  for(size_t f=0;f<nf;f++){double a=now(); weya_nc_process_frame(s,x+f*hop,out); ts[f]=now()-a; tot+=ts[f];}
  qsort(ts,nf,sizeof(double),cmp); size_t k=(size_t)(nf*0.99); if(k>=nf)k=nf-1;
  printf("{\"system\": \"hush-weya_nc\", \"input_sr\": %zu, \"model_sr\": %zu, \"frame_len\": %zu, \"frames\": %zu, \"rtf\": %.5f, \"ms_per_10ms_frame_mean\": %.4f, \"ms_per_10ms_frame_p99\": %.4f, \"load_ms\": %.1f}\n",
    sr, weya_nc_get_sample_rate(s), hop, nf, tot/(nf*(double)hop/sr), tot/nf*1e3, ts[k]*1e3, load_ms);
  return 0;
}
