function smoke_test
% Small deterministic problems; no downloaded data or full run required.
X=[-2 .3;-1 -.2;-.4 .1;.6 .15;1 -.3;2 .2]; y=[-1;-1;-1;1;1;1]; g=1+(y<0);
M=real_model(X,y,g,true,.5);
w=[.13;-.07;.1]; t=max(0,1-y.*(M.D*w)); x=[w;t+.02];
[R,G,delta,bound]=evaluate(M,x); assert(isfinite(R+G) && delta<=bound+1e-12);
check_refinement(M,x);
interceptOnly=zeros(size(w)); t0=max(0,1-y.*(M.D*interceptOnly));
check_refinement(M,[interceptOnly;t0+.02]);
[x,status,trace]=fit_arp(M,x);
check_arp(status,trace);
assert(max(M.A*x-M.b)<1e-7);
[x,status,steps]=fit_smooth(M,x); flags=split(status,"_");
assert(steps>0 && str2double(flags(end))>0,'Smoke test: SQP final stage failed (%s).',status);
assert(max(M.A*x-M.b)<1e-7);
M=real_model(X,3+X(:,1),g,false,.5);
check_refinement(M,[.1;-.1;2;3]);
[x,status,trace]=fit_arp(M,[.1;-.1;2;3]); check_arp(status,trace); [R,G]=evaluate(M,x);
assert(isfinite(R+G));
disp("Small classification and regression checks passed.");
end

function check_refinement(M,x)
[r,g,delta,bound]=refined_certificate(M,x);
assert(r<=evaluate(M,x)+1e-12 && (~M.spam || delta<=bound+1e-10));
[z,status,trace]=fit_arp_refined(M,x);
assert(~contains(status,"sqp_error"),'Smoke test: %s',status);
assert(isequal(sign(x(1:M.p)),sign(z(1:M.p))));
[rz,gz]=refined_certificate(M,z);
assert(max([0;M.A*z-M.b])<=1e-8 && rz<=r+1e-10 && gz<=g+1e-10);
assert(abs(trace(end,2)-rz)<=1e-10 && abs(trace(end,3)-gz)<=1e-10);
end

function check_arp(status,trace)
% Reject a solver that returns the feasible starting point after an error.
assert(~ismember(status,["model_failure","descent_failure"]), ...
    'Smoke test: ARP stopped with %s.',status);
assert(size(trace,1)>1 && all(isfinite(trace(:,1:3)),'all') ...
    && all(diff(trace(:,3))<=1e-6),'Smoke test: missing or invalid ARP steps.');
end
