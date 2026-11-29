function [x,status,steps]=fit_smooth(M,x)
% Eliminate minimum slacks for SQP; lift final predictions for certification.
d=size(M.D,2); z=[x(1:d);0]; steps=0; flags=zeros(1,5);
opt=optimoptions('fmincon','Algorithm','sqp','Display','off','SpecifyObjectiveGradient',true,...
    'SpecifyConstraintGradient',true,'MaxIterations',500,'OptimalityTolerance',1e-9);
grid=10.^(-2:-1:-6);
for j=1:numel(grid)
    eps0=grid(j); [h,~]=values(z(1:d)); z(end)=max(h);
    [z,~,flag,out]=fmincon(@obj,z,[],[],[],[],[],[],@cons,opt);
    flags(j)=flag; steps=steps+out.iterations;
end
x=z(1:d); if M.spam, x=[x;max(0,1-M.y.*(M.D*x))]; end
status="sqp_"+strjoin(string(flags),"_");
    function [h,B]=values(u)
        if M.spam
            t=max(0,1-M.y.*(M.D*u)); [h,~]=parts(M,[u;t]); B=zeros(d,3);
            for c=1:2
                ids=M.g==c; B(:,c+1)=-2*M.D(ids,:)'*(M.y(ids).*t(ids))/(sum(ids)*M.scale(c+1));
            end
        else
            [h,B]=parts(M,u); B=full(B);
        end
        w=u(1:M.p); h(1)=h(1)+sum((w.^2+eps0^2).^.25)/M.scale(1);
        B(1:M.p,1)=.5*w.*(w.^2+eps0^2).^(-.75)/M.scale(1);
    end
    function [v,g]=obj(vv)
        [hh,BB]=values(vv(1:d)); v=vv(end)+M.k*sum(hh); g=[M.k*sum(BB,2);1];
    end
    function [c,ce,G,Ge]=cons(vv)
        [hh,BB]=values(vv(1:d)); c=hh-vv(end); ce=[]; G=[BB;-ones(1,3)]; Ge=[];
    end
end
