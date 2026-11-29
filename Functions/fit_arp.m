function [x,status,history]=fit_arp(M,x,maxSteps)
if nargin<3, maxSteps=1500; end
validateattributes(maxSteps,{'numeric'},{'scalar','integer','positive','finite'});
p=M.p; n=numel(x); rho=M.rho; status="budget";
opt=optimoptions('quadprog','Display','off','Algorithm','interior-point-convex',...
    'ConstraintTolerance',1e-9,'OptimalityTolerance',1e-9,'MaxIterations',200);
[R,G,gap,bound]=evaluate(M,x); history=[0 R G gap bound]; a=rho-rho/(2*.75);
for it=1:maxSteps
    if R<=1e-5, status="certified"; break; end
    active=find(x(1:p)~=0); q=numel(active); I=[active;(p+1:n)']; m=numel(I);
    [h,B]=parts(M,x); W=sparse(ones(1,q),1:q,1./(2*M.scale(1)*sqrt(abs(x(active))))',1,q);
    V=[W;sparse(2,q)]; U=B(I,:)'; val=sum(sqrt(abs(x(active))))/M.scale(1);
    h(1)=h(1)+val-W*abs(x(active));
    J=[speye(q),sparse(q,m-q)];
    A=[U,V,-ones(3,1);J,-speye(q),sparse(q,1);-J,-speye(q),sparse(q,1);...
       M.A(:,I),sparse(size(M.A,1),q+1)];
    b=[U*x(I)-h;zeros(2*q,1);M.b];
    H=blkdiag(rho*speye(m),sparse(q+1,q+1));
    f=[M.k*sum(U,1)'-rho*x(I);M.k*sum(V,1)';1];
    [z,~,flag]=quadprog(H,f,A,b,[],[],[],[],[],opt);
    if flag<=0 || isempty(z), status="model_failure"; break; end
    y=zeros(n,1); y(I)=z(1:m);
    if M.spam, y(p+2:end)=max(y(p+2:end),hinge(M,y)); end
    trial=y; trial(active(abs(y(active))<=1e-8))=0;
    if M.spam, trial(p+2:end)=max(trial(p+2:end),hinge(M,trial)); end
    model=@(v) modelval(v,I,active,U,V,h,x,M.k,rho);
    if model(trial)<=model(y)+1e-11*(1+abs(model(y))), y=trial; end
    [r,g,sg,sb]=evaluate(M,y);
    if g>G-a*norm(y-x)^2+1e-8*(1+abs(G)), status="descent_failure"; break; end
    step=norm(y-x); x=y; R=r; G=g;
    history(end+1,:)=[it R G sg sb]; %#ok<AGROW>
    if R<=1e-5, status="certified"; break; end
    if step<=1e-10*(1+norm(x)), status="small_step"; break; end
end
end
function t=hinge(M,x)
t=max(0,1-M.y.*(M.D*x(1:M.p+1)));
end
function v=modelval(y,I,active,U,V,h,x,k,rho)
v0=h+U*(y(I)-x(I))+V*abs(y(active)); v=max(v0)+k*sum(v0)+rho*norm(y-x)^2/2;
end
